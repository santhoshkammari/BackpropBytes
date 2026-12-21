# 208 — Batch size & gradient accumulation

**Part:** 05 Deep Learning › Training at Scale — Memory, Precision, Parallelism, Scaling Laws
**Status:** done
**Method:** read the primary papers and framework docs → extract the formulas → draw the pictures → keep only facts confirmed in two or more sources

## What we are looking at

A training batch is not one thing. It is at least four:

1. the **micro-batch** that one forward/backward call actually processes and holds in memory,
2. the **accumulation window** (how many micro-batches are summed before one optimizer step),
3. the **data-parallel group** (how many replicas each contribute their own micro-batch), and
4. the **global (effective) batch** the optimizer effectively sees: `B_eff = B_micro × K_accum × W_dp`.

Gradient accumulation is the trick that decouples 1 from 4: run K forward/backward passes, let autograd add into the same `.grad` buffers, and only then step the optimizer. Memory is set by the micro-batch; the optimizer sees the effective batch. That is why the same knob appears in three places with three different meanings, and why most bugs in this area are not math bugs but *bookkeeping* bugs: a loss divided by the wrong count, a scheduler stepped K times too often, a gradient clipped before it was complete, or BatchNorm statistics updated K times per step.

The interesting part is what breaks. For a plain loss that is a sum over examples, accumulation is exact up to floating point. For anything that is not linear in the batch — BatchNorm, a mean over a variable number of tokens, a clip on the gradient norm, a scheduler keyed to steps, momentum keyed to updates — the equivalence needs care. This note covers the motivation for batches, the implementation, the equivalence and its exceptions.

## Deep reads

### Source 01: Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour* (2017)
**URL:** https://arxiv.org/abs/1706.02677

- The **linear scaling rule**: "When the minibatch size is multiplied by k, multiply the learning rate by k." Derived by comparing k small-batch SGD steps with one large-batch step and assuming the gradient is roughly constant over those k steps.
- That assumption fails early in training, so they add **gradual warmup**: start at the small-batch learning rate and ramp linearly to `k × η` over 5 epochs. Constant warmup was worse: error spiked when the ramp ended.
- ResNet-50, ImageNet, minibatch 8192 images on 256 GPUs, one hour, same top-1 error as the 256-image baseline (~90% scaling efficiency from 8 to 256 GPUs).
- **BatchNorm changes the loss function when the batch changes.** With BN, the loss of one sample depends on the statistics of the other samples in its minibatch. They keep the per-worker BN batch fixed at 32 and deliberately do *not* compute BN statistics across workers, so the loss being optimized stays the same as workers are added.
- **Gradient aggregation must average, not sum, across workers** (all-reduce sums). They recommend normalizing the per-worker loss by the total minibatch size `kn`, not the per-worker size `n`.
- Weight decay is a gradient term, so "scaling the cross-entropy loss is not equivalent to scaling the learning rate" — a warning that matters when you divide a loss by accumulation steps while L2 regularization sits in the loss.
- Momentum correction: if the optimizer stores `lr × update` (PyTorch-style), changing the learning rate needs a correction factor `η_{t+1}/η_t` on the momentum buffer, especially when the rate jumps up (end of warmup).

### Source 02: McCandlish et al., *An Empirical Model of Large-Batch Training* (2018)
**URL:** https://arxiv.org/abs/1812.06162

- The mini-batch gradient is an unbiased estimate of the true gradient with covariance `Σ/B` (Eq. 2.2): variance falls as `1/B`, standard deviation as `1/√B`.
- With a quadratic model they derive the optimal step size at batch `B`: `ε_opt(B) = ε_max / (1 + B_noise/B)` (Eq. 2.6), and the optimal loss improvement `ΔL_opt(B) = ΔL_max / (1 + B_noise/B)` (Eq. 2.7).
- **Noise scale** `B_noise = tr(HΣ) / (GᵀHG)` (Eq. 2.8), simplified to `B_simple = tr(Σ)/||G||²` (Eq. 2.9). Intuition: the batch size where gradient noise and gradient signal are comparable.
- Speed/data tradeoff: `S/S_min − 1 = (E/E_min − 1)⁻¹` (Eq. 2.11), and **critical batch size** `B_crit = E_min/S_min` (Eq. 2.12), predicted to be roughly `B_noise`.
- Below `B_crit`, doubling the batch nearly doubles progress per step. At `B_crit`, training takes twice as many steps *and* twice as many examples as the two ideal extremes. Above it, more batch buys little wall-clock gain.
- Noise scale grows as the loss falls, so the useful batch size grows over training. It depends on task difficulty and only indirectly on model size (through better loss).

### Source 03: Shallue et al., *Measuring the Effects of Data Parallelism on Neural Network Training* (2019)
**URL:** https://arxiv.org/abs/1811.03600

- Measured 71,638,836 loss values from 168,160 models across 35 workloads, sweeping batch size and tuning hyperparameters at each batch size.
- The batch-size/step-count relationship varies enormously between workloads; there is no single "max batch size".
- **"We find no evidence that larger batch sizes degrade out-of-sample performance."** Much of the literature's disagreement is explained by different tuning and compute budgets at different batch sizes.
- Practical rule they support: perfect scaling at small batch, diminishing returns, then no benefit; the turnover point depends on the workload.

### Source 04: Keskar et al., *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima* (2017)
**URL:** https://arxiv.org/abs/1609.04836

- The **generalization gap**: large-batch methods often reach a worse test loss even at equal training loss.
- Evidence that large-batch methods converge to *sharp* minimizers and small-batch methods to *flat* ones; the noise of small batches is the proposed cause.
- This is the pessimistic view. Shallue et al. (Source 03) and Goyal et al. (Source 01) find no gap when hyperparameters are tuned; the honest summary is that a gap *can* appear if the batch is raised without retuning, but it is not a law of large batches.

### Source 05: Smith et al., *Don't Decay the Learning Rate, Increase the Batch Size* (2018)
**URL:** https://arxiv.org/abs/1711.00489

- Decaying the learning rate and increasing the batch size have the same effect on the training curve for SGD, momentum, Nesterov and Adam.
- `B ∝ ε` if you increase the learning rate, and `B ∝ 1/(1−m)` if you increase momentum; the momentum version slightly reduced test accuracy.
- This is the cleanest statement of why learning rate and batch size are two views of one knob.

### Source 06: Granziol et al., *Learning Rates as a Function of Batch Size: A Random Matrix Theory Approach* (2020)
**URL:** https://arxiv.org/abs/2006.09092

- Random-matrix analysis of the batch Hessian gives a **linear** maximal learning rate for SGD and a **square-root** scaling for adaptive optimizers such as Adam.
- The sqrt rule for Adam is their novel claim; the linear rule for SGD recovers the known result. This explains why "double the batch, double the LR" is not the right default for Adam-family optimizers.

### Source 07: You et al., *Large Batch Training of Convolutional Networks* (LARS, 2017)
**URL:** https://arxiv.org/abs/1708.03888

- Argues linear LR + warmup is not general enough and can diverge; proposes **Layer-wise Adaptive Rate Scaling**, where each layer's trust ratio is `||w|| / (||g|| + λ||w||)`, a layer-local analogue of the noise scale.
- Scaled AlexNet to batch 8K and ResNet-50 to **32K** without accuracy loss.

### Source 08: You et al., *Large Batch Optimization for Deep Learning: Training BERT in 76 minutes* (LAMB, 2019)
**URL:** https://arxiv.org/abs/1904.00962

- LARS works for ResNet but poorly for attention models such as BERT; **LAMB** extends layer-wise adaptivity to Adam-style updates.
- BERT trained with batch size **32,868** with no performance degradation, cutting training from days to **76 minutes** on a TPUv3 Pod.
- Evidence that the right large-batch optimizer is architecture-dependent.

### Source 09: PyTorch docs, *DistributedDataParallel*
**URL:** https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html

- DDP synchronizes gradients across replicas by all-reduce; the gradients are **averaged** across ranks (each rank's local gradient has already been averaged over its own micro-batch by the loss).
- With a *summed* loss, a model on M nodes with batch N gets gradients M times smaller than the same model on one node with batch M·N. With the usual mean loss, no such factor appears.
- `no_sync()` is a context manager that disables gradient synchronization: "Within this context, gradients will be accumulated on module variables, which will later be synchronized in the first forward-backward pass exiting the context." The forward pass must be inside the context, or gradients still synchronize.
- Buffers (e.g. BatchNorm stats) are broadcast from rank 0 every iteration by default.

### Source 10: PyTorch docs, *Automatic Mixed Precision examples*
**URL:** https://docs.pytorch.org/docs/stable/notes/amp_examples.html

- Gradient accumulation "adds gradients over an effective batch of size `batch_per_iter * iters_to_accumulate` (`* num_procs` if distributed)".
- With `GradScaler`, inf/NaN checking, step skipping and scale updates must happen at **effective-batch granularity**. Gradients stay scaled and the scale factor stays constant while a batch is accumulated; unscale only just before `step`, after all gradients have been accumulated.
- The canonical snippet divides the loss by `iters_to_accumulate`, calls `scaler.scale(loss).backward()` per micro-batch, and `scaler.step`/`scaler.update` only at the boundary.

### Source 11: Hugging Face Accelerate docs, *Performing gradient accumulation with Accelerate*
**URL:** https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation

- Naive loop: `loss = loss / gradient_accumulation_steps`, `loss.backward()`, and only every K iterations `optimizer.step(); scheduler.step(); optimizer.zero_grad()`.
- In DDP, use `model.no_sync` for all but the last micro-batch to avoid a gradient all-reduce per micro-batch.
- Handles the incomplete last window: `remainder = num_samples % K`, and the final update uses fewer micro-batches.
- Gives a token-level skeleton: the correct loss is total loss over the window divided by total non-padded tokens in the window, not the average of per-batch means. It also notes that DDP averages across processes, so the loss must be multiplied by `num_processes` if you divide by a token count that already spans devices.

### Source 12: Hugging Face blog, *Fixing Gradient Accumulation* (2024)
**URL:** https://huggingface.co/blog/gradient_accumulation

- The bug: the Transformers causal-LM loss was the mean over each micro-batch's tokens; averaging those means over K micro-batches weights short micro-batches too much.
- The fix: `cross_entropy(..., reduction="sum") / num_items`, where `num_items` is the total number of non-ignored tokens in the whole accumulation window.
- This is the single most common silent gradient-accumulation error for language models.

### Source 13: Ultralytics, *Gradient Accumulation* (glossary)
**URL:** https://www.ultralytics.com/glossary/gradient-accumulation

- Lists the practical differences from a true large batch: BatchNorm sees each micro-batch; variable-length averaging is wrong unless token-weighted; gradient clipping belongs on the accumulated gradient once, just before the step.
- Also records the ImageNet-in-one-hour numbers (8192 images, 256 GPUs, linear LR + warmup) as the canonical demonstration.

### Source 14: PyTorch docs, *BatchNorm2d*
**URL:** https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html

- BN normalizes per channel over the `(N, H, W)` slices, so the statistics are computed over the *batch* dimension.
- In training it keeps running estimates of mean and variance (momentum 0.1 by default), updated on every forward pass, and uses them at evaluation.
- Consequence for accumulation: K micro-batches means K updates of the running statistics per optimizer step, and each normalization uses a micro-batch estimate, not the effective-batch one.

### Source 15: Chen et al., *Training Deep Nets with Sublinear Memory Cost* (2016)
**URL:** https://arxiv.org/abs/1604.06174

- Activation memory is the part of the memory budget that grows with batch size and depth; checkpointing recomputes activations to trade compute for memory: O(√n) memory for an n-layer net at the cost of one extra forward pass per mini-batch.
- On a 1,000-layer ResNet they cut 48 GB to 7 GB with about 30% extra runtime.
- Why it matters here: accumulation shrinks the activation term (by shrinking the micro-batch) but not parameters, gradients or optimizer state.

### Source 16: Brown et al., *Language Models are Few-Shot Learners* (GPT-3, 2020)
**URL:** https://arxiv.org/abs/2005.14165

- Table 2.1: batch size in tokens grows with model size, 0.5M (125M model) → 1M → 2M → **3.2M** for 175B; learning rate *falls* with model size, from 6.0e-4 to 0.6e-4.
- They explicitly "measure the gradient noise scale during training and use it to guide our choice of batch size" (Section 2.3), citing the McCandlish paper.
- Caution against a naive reading: the largest model has the largest batch *and* the smallest LR. Batch-size scaling is not just "bigger batch, bigger LR"; model size, optimizer and schedule are entangled.

### Source 17: OpenAI, *Techniques for training large neural networks* (2022)
**URL:** https://openai.com/index/techniques-for-training-large-neural-networks/

- Distinguishes data, pipeline, tensor and expert parallelism.
- In **pipeline parallelism**, a batch is split into **micro-batches** so stages can overlap; "gradients are averaged across microbatches, and updates to the parameters happen only once all microbatches have been completed". The word micro-batch means something different here from gradient accumulation: pipeline micro-batches run *concurrently across stages*, accumulation micro-batches run *sequentially on one device*.
- Data parallelism averages gradients across workers; that is what multiplies the effective batch by the data-parallel world size.

## The batch is a gradient estimator

For a loss `L = E_x[l(x, w)]`, the batch gradient is

`g_B = (1/B) Σ_{i=1..B} ∇l(x_i, w)`,

an unbiased estimate of `∇L` with covariance `Σ/B` (Source 02, Eq. 2.2). So the signal-to-noise ratio grows like `√B`: quadrupling the batch halves the gradient noise. That is the entire statistical story. Everything else is what the optimizer does with a lower-noise direction, and what the hardware does with a larger matrix.

This also tells you where the value stops: the noise scale `B_simple = tr(Σ)/||G||²` is exactly the batch at which gradient noise and gradient signal are comparable. Past it, you are paying for samples that barely move the update.

## Batch size motivation

Four different motivations, often confused:

- **Statistics.** Lower gradient variance, a better direction per step, fewer steps to a target loss. Returns diminish around the critical batch size.
- **Wall clock.** A step that processes 8× more examples takes far less than 8× longer on a GPU, because the hardware is underutilized at small batch. Data parallelism also multiplies the batch by the number of devices. This is why `B_crit` is a *time* question, not just a statistics question.
- **Optimizer overhead.** The optimizer, scheduler, all-reduce and host work happen once per step. Bigger batches mean fewer steps per token and less overhead per token.
- **Memory.** The batch is the main multiplier on activation memory, which is exactly the thing gradient accumulation and checkpointing attack.

The counterweight is that a batch past `B_crit` wastes compute (Source 02), and that raising the batch without retuning can hurt (Source 04), while retuning removes most of the hurt (Sources 01, 03).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A curve of training speed-up against batch size. At small batch the curve rises almost linearly, shown by a dashed 45-degree reference line. It bends over around the critical batch size and then flattens, so extra batch gives little extra speed.">
<text class="h" x="20" y="22">Speed-up vs batch size</text>
<path class="ln" d="M70,250 H460"/>
<path class="ln" d="M70,250 V50"/>
<text class="s m" x="70" y="274" text-anchor="middle">small</text>
<text class="s m" x="250" y="274" text-anchor="middle">B_crit</text>
<text class="s m" x="440" y="274" text-anchor="middle">batch size</text>
<text class="s m" x="52" y="250" text-anchor="end">1x</text>
<text class="s m" x="52" y="120" text-anchor="end">2x</text>
<text class="s m" x="52" y="60" text-anchor="end">4x</text>
<path class="gr dash" d="M70,250 L250,120"/>
<text class="s m" x="150" y="196">perfect linear speed-up</text>
<path class="la" d="M70,250 C140,190 200,140 250,120 C300,102 380,94 450,92"/>
<path class="gr dash" d="M250,250 V120"/>
<circle class="fa" cx="250" cy="120" r="4"/>
<text class="s ac" x="258" y="112">critical batch size</text>
<text class="s m" x="258" y="130">≈ gradient noise scale</text>
<text class="s" x="300" y="160">past here: 2x batch</text>
<text class="s" x="300" y="178">is far less than 2x faster</text>
<text class="s ok" x="90" y="210">here: 2x batch ≈ 2x faster</text>
<text class="s m" x="70" y="294">noise scale grows as the loss falls, so B_crit moves right over training</text>
</svg>
<figcaption>Doubling the batch helps almost linearly until the gradient noise scale, then flattens: the critical batch size is the knee (McCandlish et al., Eq. 2.7 and 2.12).</figcaption>
</figure>

## Micro-batch implementation

The minimal correct loop, with the four bookkeeping rules marked:

```python
model.train()
for step, batch in enumerate(loader):
    with autocast("cuda"):
        loss = criterion(model(batch.x), batch.y) / K   # 1. average, not sum
    scaler.scale(loss).backward()                        # 2. adds into .grad
    if (step + 1) % K == 0:
        scaler.unscale_(opt)                            # 3. unscale once
        clip_grad_norm_(model.parameters(), 1.0)         #    clip once, after
        scaler.step(opt); scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()                                    # 4. one step per update
```

Rules behind each line:

1. **Average, not sum.** If the per-micro-batch loss is a mean over its `m` examples, dividing by K makes the accumulated gradient `(1/K) Σ_k (1/m) Σ_i ∇l_i = (1/(Km)) Σ_all ∇l`, exactly the gradient of the mean over the effective batch. Forgetting the division gives K times too large a gradient (and, with clipping, hides it: the clip just rescales it back).
2. **`.grad` accumulates by default.** `backward()` adds into the existing buffer. That is the whole mechanism; there is no extra API.
3. **Unscale and clip once.** With AMP the scale must stay constant across the window; `unscale_` only after all micro-batches (Source 10). Clipping per micro-batch clips partial gradients: for K independent noise terms the accumulated norm is roughly `√K` times a micro-batch norm, so the same threshold bites differently.
4. **One optimizer and scheduler step.** The optimizer update, weight decay, momentum buffer and LR schedule all belong to the effective batch, not the micro-batch.

Additional implementation notes:

- **DDP:** wrap all but the last micro-batch in `model.no_sync()` (Source 09, Source 11). The last backward triggers the single all-reduce. Since DDP *averages* across ranks, the effective batch is multiplied by the world size, and the loss must be a mean over the local micro-batch for the usual convention to hold.
- **Incomplete last window:** either drop the tail (a partial batch is a different effective size and disturbs the LR schedule), or divide by the actual number of micro-batches in that window (Source 11's `remainder`). Both are defensible; silently dividing by K for a window of 3 when K=4 is not.
- **`zero_grad`:** must be outside the inner loop. `set_to_none=True` avoids a memset over the whole gradient buffer and is the usual choice.
- **AMP:** `scaler.step` may skip a step when it finds inf/NaN. Then the LR scheduler must not advance either, or the schedule and the weights drift apart. `scaler.update()` only at the boundary (Source 10).
- **Weight decay:** decoupled weight decay in the optimizer applies once per step, which matches the large batch. L2 regularization inside the loss is scaled by `1/K` along with the data loss, effectively weakening it K times (Goyal's Remark 1). Prefer decoupled decay.

## Micro-batch vs global batch

The same word, "batch", is used for four nested objects. Keep them apart:

| Name | What it counts | Set by |
|---|---|---|
| micro-batch `B_micro` | examples in one forward/backward | memory |
| accumulation `K` | micro-batches per optimizer step | desired effective batch |
| data-parallel `W` | replicas, each with its own micro-batch | hardware |
| effective/global `B_eff` | `B_micro × K × W` | the three above |

Two more distinctions worth making:

- **Gradient accumulation micro-batches are sequential.** They reuse the same weights and the same gradient buffer; only one set of activations is alive at a time. **Pipeline-parallel micro-batches are concurrent.** Different stages work on different micro-batches at once to fill the pipeline, and gradients are averaged when the pipeline drains (Source 17). Same name, different memory and scheduling story.
- **A "big batch" is one sample of `B_eff` examples without replacement; an accumulation window is K consecutive samples.** Distributionally similar if the loader shuffles, not identical, and not bitwise identical because dropout masks and data order differ. Equivalence is in expectation, not in bits.

So: accumulation changes *how* the batch is executed, not *what* the batch is, as long as the loss is averaged and the step boundary is respected. It does not make training faster (same FLOPs, more sequential steps); it makes a larger batch fit.

## Effective batch size

`B_eff = B_micro × K × W`. In tokens, multiply by the sequence length or count real tokens after packing.

Example: micro-batch 8 sequences, accumulation 4, 8 GPUs → 8 × 4 × 8 = **256 sequences** per optimizer step.

Why it is the number that matters:

- **Learning rate and schedule are functions of `B_eff`**, not of the micro-batch. Steps per epoch = `N / B_eff`. If you double K and keep the scheduler's total steps, you have silently halved the tokens the schedule was designed for.
- **Warmup and decay are counted in optimizer steps.** Change `B_eff` and you change what "500 warmup steps" means in tokens.
- **The critical batch size is a property of the model, data and loss**, not of your memory layout. If `B_eff` is far past it, accumulation is buying nothing but a smoother curve; if far below it, you are leaving speed on the table (Source 02).
- **With data parallelism, `W` multiplies the batch but also divides the gradient** (DDP averages), so the per-example gradient contribution is unchanged. This is why you can add GPUs without retuning the LR *if* you keep the per-worker batch fixed and scale LR with the total.

## Gradient accumulation for memory

Peak training memory is roughly

`params + grads + optimizer state + activations + workspace`.

Accumulation attacks only the **activations** term, because it is the only one proportional to the micro-batch. Parameters, gradients and Adam's two moments are per-parameter and do not care how many micro-batches you run. That is why accumulation alone cannot make a model that does not fit in memory fit: it cannot shrink the weights. It can let you keep a large *batch* while keeping a small *micro-batch*.

Two useful combinations:

- **Accumulation + checkpointing.** Checkpointing recomputes activations, cutting the activation term further at the cost of roughly one extra forward pass (Source 15: 48 GB → 7 GB on a 1,000-layer ResNet, +30% runtime). The two multiply: small micro-batch × recomputation.
- **Accumulation + ZeRO/FSDP.** Sharding attacks the parameter/gradient/optimizer terms; accumulation attacks activations. Different terms, both useful.

The cost is time: K micro-batches run one after another with no extra parallelism, so the wall-clock per optimizer step is roughly K times a single step (minus the optimizer work you no longer do K times). If the goal is speed rather than memory, use data parallelism, not accumulation. If the micro-batch is so small that the GPU is idle, accumulation can even *increase* total time because each small kernel is latency-bound.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Two stacked memory bars. The left bar is one micro-batch of 1: a fixed block for parameters, gradients and optimizer state, plus a small activation block. The right bar is accumulation of 4 micro-batches: the fixed block is the same, the activation block is 4 times taller, but the peak is drawn as only one micro-batch because micro-batches run one at a time.">
<text class="h" x="20" y="22">Memory: accumulation does not help the fixed part</text>
<text class="s m" x="90" y="52" text-anchor="middle">1 micro-batch</text>
<text class="s m" x="300" y="52" text-anchor="middle">accumulate 4</text>
<rect class="bx" x="60" y="70" width="60" height="60"/>
<text class="s" x="130" y="104">optimizer state</text>
<rect class="bx" x="60" y="130" width="60" height="40"/>
<text class="s" x="130" y="154">parameters</text>
<rect class="bx" x="60" y="170" width="60" height="40"/>
<text class="s" x="130" y="194">gradients</text>
<rect class="bxa" x="60" y="210" width="60" height="30"/>
<text class="s ac" x="130" y="230">activations (1x)</text>
<path class="ln" d="M82,240 V280" marker-end="url(#t208m1)"/>
<text class="s m" x="90" y="300">peak = fixed + 1 activation</text>
<rect class="bx" x="270" y="70" width="60" height="60"/>
<text class="s" x="340" y="104">same</text>
<rect class="bx" x="270" y="130" width="60" height="40"/>
<text class="s" x="340" y="154">same</text>
<rect class="bx" x="270" y="170" width="60" height="40"/>
<text class="s" x="340" y="194">same</text>
<rect class="bxa" x="270" y="210" width="60" height="30"/>
<rect class="bxa dash" x="270" y="240" width="60" height="30"/>
<rect class="bxa dash" x="270" y="270" width="60" height="30"/>
<text class="s ac" x="340" y="230">4 windows, but ...</text>
<text class="s ac" x="340" y="250">... one at a time</text>
<path class="la" d="M252,210 H240 V240 H252"/>
<text class="s ac" x="236" y="230" text-anchor="end">peak stays here</text>
<text class="s ok" x="60" y="322">the activation peak is the micro-batch, not the effective batch</text>
<defs><marker id="t208m1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Accumulation multiplies the number of micro-batches, not the peak: the weights, gradients and optimizer state are unchanged and only one micro-batch's activations are alive.</figcaption>
</figure>

## Scheduler and clipping

**Scheduler.** Step it once per optimizer step. With `B_eff` fixed, total steps = `tokens / B_eff`. Two habits keep it honest:

- Count in tokens, not steps, when you might change `B_eff` (`lr = f(tokens_seen)`); then the same schedule means the same thing at any batch size.
- Warm up. The linear scaling rule's derivation assumes the gradient is constant across the k steps being merged, which is false early (Source 01). Gradual warmup over 5 epochs was what made 8K batches match the baseline.

**Learning-rate scaling.** The starting heuristics:

- **Linear** `η ∝ B` for plain SGD/momentum (Source 01, and Source 05 for the equivalence with LR decay).
- **Square root** `η ∝ √B` for Adam-family adaptive optimizers (Source 06), which is why "double batch, double LR" often blows up Adam.
- Stop increasing past the critical batch size: there is no more signal to exploit, only more noise reduction you already have (Source 02).
- Warmup + clipping + normalization are usually more important than the exact exponent.

**Clipping.** Compute the global norm over *all* parameters after *all* micro-batches, then clip once, before the step. With AMP, unscale first (Source 10). If you clip inside the loop, each micro-batch is clipped against the same `max_norm` but with a smaller norm, so the effective threshold on the accumulated gradient depends on K in a non-obvious way. For a typical transformer, clipping at global norm 1.0 is the common setting; the exact number is a hyperparameter, but the *placement* is not.

**Momentum correction.** If the optimizer stores `lr × velocity` (as PyTorch does), a change in LR (e.g. the jump at the end of warmup) should be accompanied by scaling the momentum buffer by `η_{t+1}/η_t` (Source 01, Remark 2). Few frameworks do it; it explains some warmup instability.

## Batch normalization exception

For most layers the accumulated gradient is exact. BatchNorm is the exception that matters:

- BN computes `μ, σ` **across the batch** for normalization, and updates running estimates on **every forward pass** (Source 14).
- With K micro-batches, each normalization uses a micro-batch estimate and the running stats get K updates per optimizer step. The model is training on a different function from the one a true large batch would train, and its inference statistics are a moving average of small-batch statistics (Source 01 §2.3 makes the loss-function argument; Sources 13 and the HF/Ultralytics discussions make the running-stats argument).
- The effect shrinks as the micro-batch grows: with 64 examples per micro-batch the statistics are decent; with 2 they are erratic.

What to do, in order of preference:

1. Make the micro-batch big enough that BN statistics are stable.
2. Use `SyncBatchNorm` across data-parallel ranks (statistics over all replicas for each micro-batch) — better, but still not across accumulation steps.
3. Replace BN with GroupNorm/LayerNorm/RMSNorm. These are per-example (or per-example-group), so they are completely unaffected by accumulation. This is why transformer training mostly does not care about the exception.
4. If you must match a large-batch BN exactly, run BN in a separate pass over a concatenated batch (memory permitting), or keep BN in eval mode and update statistics on full batches.

Also note the interaction with the *loss*: because BN makes each example's loss depend on its batch-mates, the average of micro-batch losses is not the full-batch loss even before running stats are considered.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top panel: one batch of 8 examples feeding BatchNorm, which computes one mean and variance over all 8 and updates the running stats once. Bottom panel: the same 8 examples split into 4 micro-batches of 2, each computing its own mean and variance and updating the running stats, so there are 4 updates per optimizer step. A note says LayerNorm and RMSNorm are per example and unaffected.">
<text class="h" x="20" y="22">BatchNorm sees the micro-batch</text>
<rect class="bx" x="30" y="42" width="360" height="46" rx="5"/>
<text class="s m" x="40" y="60">one batch of 8</text>
<circle class="fa" cx="60" cy="74" r="4"/><circle class="fa" cx="80" cy="74" r="4"/><circle class="fa" cx="100" cy="74" r="4"/><circle class="fa" cx="120" cy="74" r="4"/><circle class="fa" cx="140" cy="74" r="4"/><circle class="fa" cx="160" cy="74" r="4"/><circle class="fa" cx="180" cy="74" r="4"/><circle class="fa" cx="200" cy="74" r="4"/>
<path class="ln" d="M210,65 H250" marker-end="url(#t208m2)"/>
<rect class="bxo" x="252" y="49" width="128" height="32"/>
<text class="s mono" x="316" y="70" text-anchor="middle">μ, σ over 8</text>
<text class="s ok" x="390" y="70">1 update</text>
<rect class="bx" x="30" y="120" width="360" height="130" rx="5"/>
<text class="s m" x="40" y="140">same 8, 4 micro-batches of 2</text>
<rect class="bxa" x="45" y="150" width="80" height="30"/>
<circle class="fa" cx="60" cy="165" r="4"/><circle class="fa" cx="80" cy="165" r="4"/>
<rect class="bxa" x="45" y="186" width="80" height="30"/>
<circle class="fa" cx="60" cy="201" r="4"/><circle class="fa" cx="80" cy="201" r="4"/>
<rect class="bxa" x="45" y="222" width="80" height="30"/>
<circle class="fa" cx="60" cy="237" r="4"/><circle class="fa" cx="80" cy="237" r="4"/>
<rect class="bxa" x="45" y="258" width="80" height="30"/>
<circle class="fa" cx="60" cy="273" r="4"/><circle class="fa" cx="80" cy="273" r="4"/>
<path class="ln" d="M130,165 H160" marker-end="url(#t208m2)"/>
<path class="ln" d="M130,201 H160" marker-end="url(#t208m2)"/>
<path class="ln" d="M130,237 H160" marker-end="url(#t208m2)"/>
<path class="ln" d="M130,273 H160" marker-end="url(#t208m2)"/>
<text class="s mono" x="164" y="170">μ1, σ1</text>
<text class="s mono" x="164" y="206">μ2, σ2</text>
<text class="s mono" x="164" y="242">μ3, σ3</text>
<text class="s mono" x="164" y="278">μ4, σ4</text>
<text class="s wa" x="245" y="170">4 running-stat updates</text>
<text class="s wa" x="245" y="206">per optimizer step</text>
<text class="s m" x="245" y="242">each normalizes with</text>
<text class="s m" x="245" y="258">a different μ, σ</text>
<text class="s ok" x="30" y="312">LayerNorm / RMSNorm / GroupNorm: per example → unaffected</text>
<defs><marker id="t208m2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>With accumulation, BatchNorm normalizes with micro-batch statistics and updates its running estimates once per micro-batch; per-example normalizers do not care.</figcaption>
</figure>

## Large-batch learning rates

The history, in three steps:

1. **Linear scaling + warmup** (Source 01) made 8K-image batches match the 256-image baseline on ImageNet, with 256 GPUs in one hour.
2. **Layer-wise adaptive methods** (LARS, Source 07) pushed ResNet-50 to 32K; **LAMB** (Source 08) pushed BERT to 32,868. The lesson: for very large batches the global LR rule is too blunt; per-layer trust ratios keep each layer's update sane.
3. **Noise-scale theory** (Source 02) explained the ceiling: past `B_crit`, more batch does not buy more progress. The right LR stops growing there, and the right batch grows over training as the noise scale grows.

Nuances that a "scale LR with batch" slogan misses:

- **Adam prefers sqrt** (Source 06) over linear. The exponent is optimizer-dependent.
- **Model size matters.** GPT-3 uses *larger* batches and *smaller* LRs as it grows (Source 16, Table 2.1). Larger models are noisier at the same batch, but their optimal LR is lower; the batch is chosen near the noise scale, not by a fixed LR-to-batch ratio.
- **Warmup is not optional** at large batch; it patches the linear rule exactly where the constant-gradient assumption fails.
- **Generalization is contested.** Keskar et al. (Source 04) found sharp minima and a gap; Goyal and Shallue (Sources 01, 03) found none with proper tuning. Treat "large batch hurts" as "large batch without retuning hurts".

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A sketch of learning rate against batch size. The linear rule rises steeply through the origin, the square-root rule rises more gently, and both are capped by a dashed horizontal line at the optimal learning rate. A vertical dashed line marks the critical batch size where more batch stops helping.">
<text class="h" x="20" y="22">LR scaling is not one rule</text>
<path class="ln" d="M70,230 H450"/>
<path class="ln" d="M70,230 V60"/>
<text class="s m" x="70" y="252" text-anchor="middle">0</text>
<text class="s m" x="420" y="252" text-anchor="middle">batch size</text>
<text class="s m" x="62" y="230" text-anchor="end">0</text>
<text class="s m" x="60" y="112" text-anchor="end">lr*</text>
<path class="la" d="M70,230 L250,100"/>
<text class="s ac" x="255" y="100">linear (SGD)</text>
<path class="lo" d="M70,230 C160,180 220,130 310,116"/>
<text class="s ok" x="312" y="118">sqrt (Adam)</text>
<path class="gr dash" d="M70,100 H450"/>
<text class="s m" x="380" y="92">max stable lr</text>
<path class="gr dash" d="M300,230 V100"/>
<text class="s m" x="300" y="252" text-anchor="middle">B_crit</text>
<text class="s" x="90" y="170">below B_crit: more batch,</text>
<text class="s" x="90" y="188">more lr can help</text>
<text class="s wa" x="312" y="150">past B_crit: more batch,</text>
<text class="s wa" x="312" y="168">no more speed</text>
<text class="s m" x="70" y="274">the exponent (1 vs 1/2) is optimizer-dependent; the cap is not</text>
</svg>
<figcaption>Linear scaling for SGD, square-root for Adam, and a ceiling: the useful learning rate stops growing at the critical batch size (Goyal et al.; Granziol et al.; McCandlish et al.).</figcaption>
</figure>

## Common pitfalls

- **Forgetting to divide the loss by K** (or dividing twice, e.g. also in the criterion). Symptom: the loss curve looks fine because you see the un-divided micro-batch loss, but the gradients are K times larger and the LR behaves K times larger.
- **Stepping the scheduler per micro-batch.** The LR decays K times too fast, and the warmup ends K times too early.
- **Clipping per micro-batch.** The threshold means something different; the accumulated gradient is no longer clipped at `max_norm`.
- **`zero_grad()` inside the window.** Only the last micro-batch survives.
- **BatchNorm.** Running stats updated K times per step; normalization uses micro-batch statistics.
- **Averaging means over variable-length sequences.** Weight by tokens, not by micro-batch (Source 12).
- **Forgetting `no_sync()` in DDP.** You get K all-reduces per step, which can dominate the runtime. (Correctness is usually preserved because DDP averages each time, but it is wasteful; with unusual loss scaling it can also change the result.)
- **`scaler.step()` per micro-batch.** Unscales partial gradients and breaks the constant-scale invariant (Source 10).
- **Changing `B_eff` without changing the schedule/LR.** Same code, different training run.
- **Expecting accumulation to be faster.** It is a memory-for-time trade, not a speedup.

## The single fact

Gradient accumulation is exact for a batch-linear loss and wrong for everything batch-dependent: the gradient is just a sum, but BatchNorm, token-weighted means, gradient clipping, optimizer/scheduler steps and momentum are all functions of where the step boundary is. Get the boundary right, average the loss, and treat the rest as exceptions you must check one by one.

## What is still missing

- A local experiment measuring the BN discrepancy (same seed, accumulation vs true batch) would turn the qualitative claim into a number.
- The exact `B_crit` for a small transformer here could be estimated with the McCandlish two-batch noise-scale trick; not done.
- Pipeline-parallel micro-batching (GPipe schedule) is only touched on; it belongs to the parallelism topic.

## Next targets

- 206 GPU & memory fundamentals
- 207 Precision lineage
- 209 Parallelism lineage: DP → DDP → ZeRO/FSDP → tensor/pipeline → 3D/4D
- 211 Scaling laws
