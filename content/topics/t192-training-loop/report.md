# 192 — The training loop

**Part:** 05 Deep Learning > PyTorch & the Training Loop
**Status:** done
**Started:** 2026-12-21
**Method:** Source-first deep read (PyTorch docs and notes, Hugging Face Accelerate, Unsloth, CS231n, Karpathy) → cross-check behavior and numbers → notes grown into this report.

## What this covers

Eight sub-topics, one loop:

1. Seven lines that run the world
2. Training step anatomy
3. Metrics tracking
4. Validation mode
5. Learning rate scheduling
6. Gradient accumulation
7. Gradient accumulation with custom loss scaling
8. Inference: two switches, not one

Everything here is about the distance between this

```python
out = model(x); loss = criterion(out, y)
loss.backward(); optimizer.step(); optimizer.zero_grad()
```

and a loop that you can trust for a week-long run.

---

## 1. Seven lines that run the world

Stripped to the bone, a training epoch is seven lines:

```python
for x, y in loader:                              # 1. next batch
    x, y = x.to(device), y.to(device)            # 2. move data
    optimizer.zero_grad(set_to_none=True)        # 3. clear old grads
    out = model(x)                              # 4. forward
    loss = criterion(out, y)                    # 5. scalar loss
    loss.backward()                             # 6. fill .grad
    optimizer.step()                            # 7. update weights
```

Every training script is this loop plus bookkeeping. The bookkeeping is what separates a script that runs from a run you can trust: metrics that are averaged correctly, validation that does not silently corrupt the model, a schedule that actually anneals, accumulation that is numerically equivalent to a big batch, and inference that uses the right mode for the right reason.

The order is not style, it is semantics:

- `zero_grad` **before** `backward`, because `backward` **adds** into `.grad`; it never replaces it.
- `backward` **before** `step`, because `step` reads `.grad`.
- `step` before the next `zero_grad`, or you throw away the gradients you just applied.
- scheduler step **after** optimizer step (section 5).

That accumulation behavior is not an accident to work around: it is what makes gradient accumulation (section 6) and multi-task losses work with no extra machinery. `zero_grad` exists to end the accumulation window.

Source: [Training with PyTorch](https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html).

## 2. Training step anatomy

### Forward

`out = model(x)` runs the layers and, because parameters have `requires_grad=True` and grad mode is on, records every operation in the autograd graph. Each op that needs its input later for the backward keeps a reference to it: the *saved tensors*. That is why training memory is dominated by activations, not parameters: a 1 GB model can need 20 GB for the forward graph of one batch.

Call `model.train()` at the start of an epoch. It sets `training=True` on every submodule, recursively; dropout and batch-norm read that flag (sections 4 and 8).

### Loss

`criterion(out, y)` returns a 0-dim tensor with `requires_grad=True`. Keep it as a tensor for `backward`; call `.item()` only for logging. `.item()` copies to the CPU and synchronizes the GPU, so doing it every step costs more than you think.

### Backward

`loss.backward()`:

- starts from the loss, walks the graph in reverse topological order;
- each op computes a vector-Jacobian product from the incoming gradient and its saved tensors, applying the chain rule;
- **accumulates** into `param.grad` with `+=` on each leaf parameter;
- frees the graph buffers as it goes (`retain_graph=False` by default).

Two consequences:

- Calling `backward()` twice on the *same* loss raises `RuntimeError: Trying to backward through the graph a second time`. Pass `retain_graph=True` only when you really need a second pass through one graph (rare; a double backward for a gradient penalty, for example).
- Accumulation across microbatches needs no `retain_graph`: each microbatch builds its own graph and backward frees it before the next one.

### Step

`optimizer.step()` runs under `torch.no_grad()` internally. It reads `p.grad` for every parameter in its groups and updates `p` in place:

- SGD with momentum: `buf = m*buf + g`, `p -= lr*buf`.
- Adam: keeps first and second moments `m`, `v` per parameter (two extra tensors each: that is the "Adam costs 3x memory" rule), bias-corrects them, then `p -= lr * m_hat / (sqrt(v_hat) + eps)`.
- AdamW: weight decay applied directly to the parameter, decoupled from the adaptive gradient. Adam's L2-in-the-gradient is not equivalent for adaptive methods ([AdamW, arXiv:1711.05101](https://arxiv.org/abs/1711.05101); [Adam, arXiv:1412.6980](https://arxiv.org/abs/1412.6980)).

### Zero

`optimizer.zero_grad()` resets the buffers. Since PyTorch 2.0 the default is `set_to_none=True`:

- it drops the tensor instead of writing zeros into it (less memory traffic);
- parameters that received no gradient keep `.grad is None`;
- optimizers treat `None` and `0` differently: a `None` gradient skips the update for that parameter, a zero gradient still applies momentum and weight decay to it. That matters for sparse embeddings and masked branches.

The [zero_grad docs](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html) call this out explicitly.

### The details that bite

- **Clipping** goes after `backward` and before `step`:
  `norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
  It computes one global 2-norm across all parameter gradients as if they were concatenated, scales *all* gradients by the same factor when the norm exceeds the threshold, and returns the pre-clip norm. Log that value; a norm that explodes is the earliest sign of instability. Origin: exploding gradients in RNNs ([Pascanu et al., arXiv:1211.5063](https://arxiv.org/abs/1211.5063)).
- **Detach carried state.** Truncated backprop through time: `h = h.detach()` between chunks. Without it the graph spans the whole sequence and backward reaches the start.
- **`set_detect_anomaly(True)`** while hunting a NaN: it points at the op that produced it, at a large slowdown. Use it once, then remove it.
- **Never keep `loss` tensors** in a list without detaching (section 3).

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Forward pass builds a tape of saved tensors; backward walks it right to left and frees it; the optimizer then steps.">
<defs><marker id="r192a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r192b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One step: build the tape, then eat it</text>
<text class="s m" x="20" y="42">forward</text>
<rect class="bx" x="20" y="50" width="64" height="34" rx="5"/>
<text class="mono" x="52" y="72" text-anchor="middle">x, y</text>
<path class="ln" d="M84,67 H104" marker-end="url(#r192a)"/>
<rect class="bxa" x="104" y="50" width="64" height="34" rx="5"/>
<text class="mono" x="136" y="72" text-anchor="middle">op 1</text>
<path class="ln" d="M168,67 H188" marker-end="url(#r192a)"/>
<rect class="bx" x="188" y="50" width="52" height="34" rx="5"/>
<text class="mono" x="214" y="72" text-anchor="middle">h1</text>
<path class="ln" d="M240,67 H260" marker-end="url(#r192a)"/>
<rect class="bxa" x="260" y="50" width="64" height="34" rx="5"/>
<text class="mono" x="292" y="72" text-anchor="middle">op 2</text>
<path class="ln" d="M324,67 H344" marker-end="url(#r192a)"/>
<rect class="bx" x="344" y="50" width="52" height="34" rx="5"/>
<text class="mono" x="370" y="72" text-anchor="middle">loss</text>
<path class="ln" d="M396,67 H416" marker-end="url(#r192a)"/>
<rect class="bxo" x="416" y="50" width="44" height="34" rx="5"/>
<text class="mono" x="438" y="72" text-anchor="middle">step</text>
<rect class="bx dash" x="110" y="104" width="52" height="22" rx="3"/>
<text class="s m" x="136" y="119" text-anchor="middle">saved</text>
<rect class="bx dash" x="266" y="104" width="52" height="22" rx="3"/>
<text class="s m" x="292" y="119" text-anchor="middle">saved</text>
<path class="lo" d="M370,84 V150 H34" marker-end="url(#r192b)"/>
<text class="s ok" x="196" y="168">backward: right to left, chain rule</text>
<text class="s m" x="196" y="186">each op uses its saved tensors once, then frees them</text>
</svg>
<figcaption>The forward pass records what backward will need; backward walks the record in reverse and releases it. The optimizer then reads the accumulated gradients.</figcaption>
</figure>

## 3. Metrics tracking

The naive version is wrong in two ways:

```python
losses = []
for x, y in loader:
    loss = criterion(model(x), y)
    losses.append(loss)          # BUG: keeps the graph alive
print(sum(losses) / len(losses))  # BUG: unweighted batch mean
```

**Bug 1: keeping graph tensors.** Each `loss` holds a reference to its whole graph. Over an epoch you keep every activation of every batch alive and run out of memory. Use `loss.item()` (float, graph freed) or `loss.detach()` if you need a tensor.

**Bug 2: averaging batch means.** With a dataloader that drops nothing, the last batch is smaller. The mean of per-batch means gives that small batch the same weight as a full one. Weight by the number of samples (or tokens):

```python
n, total, correct = 0, 0.0, 0
for x, y in loader:
    out = model(x)
    total += criterion(out, y).item() * y.size(0)
    correct += (out.argmax(1) == y).sum().item()
    n += y.size(0)
print(total / n, correct / n)
```

For a token-level language-model loss, weight by tokens, not sequences (section 7).

**Metrics that do not lie.** Accuracy is a bad default under imbalance: a 99%-negative dataset gives 99% accuracy to a model that always says "negative". Track what the decision needs: per-class precision/recall, F1, AUROC, a confusion matrix, calibration. Karpathy's recipe puts it well: a good metric you can trust is worth more than a slightly better model ([A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/)).

**TorchMetrics** does the bookkeeping for you:

```python
from torchmetrics.classification import MulticlassAccuracy
acc = MulticlassAccuracy(num_classes=10).to(device)
for x, y in loader:
    acc.update(model(x), y)       # accumulates state, not graphs
print(acc.compute()); acc.reset()
```

Metric objects keep just enough state (counts, sums) to compute exactly across batches and processes; `compute()` gives the epoch number, `reset()` starts over. For a loop you own, a counter is often less code; use TorchMetrics when you need distributed aggregation or a metric zoo ([TorchMetrics](https://lightning.ai/docs/torchmetrics/stable/)).

**What to log.** TensorBoard (`torch.utils.tensorboard.SummaryWriter`) or any tracker:

```python
writer.add_scalar("train/loss", loss.item(), step)
writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
writer.add_scalar("train/grad_norm", grad_norm, step)
writer.add_scalar("val/loss", val_loss, epoch)
```

- Use a **global step** on the x-axis, not epoch, so runs of different lengths line up.
- Log every N steps, not every step: each `.item()` is a GPU sync and each write is I/O. In small models, per-step logging can double the step time.
- Log what you would need to debug at 3 a.m.: train and val loss, learning rate, grad norm, throughput (samples/s), and occasionally weight/gradient histograms. TensorBoard histogram of `p.grad` finds vanishing layers instantly.
- Train and val loss must use the same reduction, or the curves are not comparable.

Source: [TensorBoard tutorial](https://docs.pytorch.org/tutorials/intermediate/tensorboard_tutorial.html).

## 4. Validation mode

The validation loop is the training loop minus three lines (`zero_grad`, `backward`, `step`), plus two switches:

```python
def evaluate(model, loader):
    was_training = model.training
    model.eval()                          # switch 1: layer behavior
    total = n = 0
    with torch.inference_mode():          # switch 2: no graph
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += criterion(model(x), y).item() * y.size(0)
            n += y.size(0)
    model.train(was_training)             # restore, do not assume
    return total / n
```

What `model.eval()` changes, recursively:

- **Dropout** becomes the identity. No mask, no scaling.
- **BatchNorm** uses `running_mean` / `running_var` and does *not* update them. In train mode it normalizes with the batch's own statistics and updates the running estimates with momentum (default 0.1).
- Gotcha: with `track_running_stats=False`, batch norm has no running estimates and uses batch statistics **even in eval mode** ([BatchNorm2d docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)).

What `torch.no_grad()` changes: autograd records nothing, so the graph is not built and activations are not saved. The forward pass is cheaper and memory drops.

`torch.inference_mode()` is a stronger `no_grad`: it also disables view tracking and version-counter bumps, which is measurably faster for pure inference. The restriction: tensors created inside it cannot later be used in an autograd-recorded computation ([inference_mode docs](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)).

Neither switch implies the other. Section 8 is the full matrix.

Two silent bugs:

- `no_grad()` without `eval()`: dropout stays on and batch norm normalizes with, and **updates**, its running stats from the validation set. The val number is noisy and slightly wrong, and the model is quietly corrupted.
- `eval()` without restoring `train()`: the next epoch trains with dropout off and batch norm frozen. The loss often still goes down for a while, which is what makes it nasty.

## 5. Learning rate scheduling

A scheduler mutates `optimizer.param_groups[i]["lr"]`; the optimizer reads it at the next `step()`. Nothing else is magic.

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
for step, (x, y) in enumerate(loader):
    ...
    optimizer.step()
    scheduler.step()          # after optimizer.step()
```

- Call it **after** `optimizer.step()`. PyTorch warns when you call it before, and the off-by-one means the first step uses a changed lr.
- **Per-epoch or per-step decides the shape.** `CosineAnnealingLR(T_max=epochs)` with one scheduler step per epoch is the classic; `T_max=total_steps` with one step per batch is the smooth version. Both are "cosine", they look different.
- **`ReduceLROnPlateau`** is the exception: it needs a metric, `scheduler.step(val_loss)`. It multiplies the lr by `factor` (default 0.1) after `patience` epochs without improvement.
- **`OneCycleLR`** must be constructed with `total_steps` (or `epochs * steps_per_epoch`) and stepped **every batch**, not every epoch.

Why schedules at all:

- **High lr early** makes fast progress and escapes bad regions.
- **Low lr late** lets the model settle: a large lr keeps the loss bouncing around the minimum.
- **Warmup** covers the first steps, where the weights are random, gradients are large, and Adam's second-moment estimate is built from very few samples. The original Transformer used `lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)` with 4000 warmup steps ([Attention Is All You Need, arXiv:1706.03762](https://arxiv.org/abs/1706.03762)). The LayerNorm paper explains why warmup is critical for post-LN transformers and unnecessary for pre-LN ([arXiv:2002.04745](https://arxiv.org/abs/2002.04745)).
- **Cosine decay** ([SGDR, arXiv:1608.03983](https://arxiv.org/abs/1608.03983)) is the default because it spends more steps at low lr than linear decay, and warm restarts are a free variant.
- **One-cycle** ([CLR, arXiv:1506.01186](https://arxiv.org/abs/1506.01186); [Super-Convergence, arXiv:1708.07120](https://arxiv.org/abs/1708.07120)): one big cycle, lr up then down, often with momentum moving the opposite way. It can train in far fewer epochs, and it is sensitive to `max_lr`.
- **Plateau** is the schedule for when you cannot afford a full budget and want the metric to decide.

Practical rules:

- **Log the lr every step.** Most "the model stopped learning" bugs are a schedule that already annealed to ~0, or warmup that never ended because steps were counted per epoch instead of per batch.
- **With gradient accumulation, count optimizer steps**, not microbatches (section 6).
- **Tune lr for the effective batch.** Roughly linear scaling with batch size (with warmup) up to a point, square-root scaling beyond it. If accumulation multiplies your batch by 4 and you keep the lr, the run is effectively 4x higher lr per update than what you tuned.
- **Use a range test** (CLR) when you have no idea: sweep lr up over one epoch, plot loss, pick just before the loss turns up.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three learning rate shapes: warmup then cosine decay, one-cycle up then down, and a plateau schedule that steps down when the metric stalls.">
<text class="h" x="20" y="22">Three shapes of lr over training</text>
<path class="ln" d="M60,200 H440"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="52" y="48" text-anchor="end">lr</text>
<text class="s m" x="434" y="220">step</text>
<path class="la" d="M60,196 L110,60 C190,60 260,186 430,192"/>
<path class="lo" d="M60,178 C120,170 170,56 230,52 C300,52 370,170 430,190"/>
<path class="lw dash" d="M60,90 H180 V120 H280 V152 H370 V186 H430"/>
<text class="ac" x="300" y="110">warmup + cosine</text>
<text class="ok" x="300" y="62">one-cycle</text>
<text class="wa" x="300" y="142">plateau</text>
<text class="s m" x="66" y="120">warmup</text>
<path class="gr dash" d="M110,60 V200"/>
</svg>
<figcaption>Same axes, three schedules: warmup then cosine decay, one-cycle (up then down once), and a plateau schedule that cuts the lr when the metric stalls.</figcaption>
</figure>

## 6. Gradient accumulation

Goal: get the effect of batch `A × B` without holding `A` batches of activations.

```python
A = 4
optimizer.zero_grad(set_to_none=True)
for i, (x, y) in enumerate(loader):
    out = model(x)
    loss = criterion(out, y)
    (loss / A).backward()                 # grads add up in .grad
    if (i + 1) % A == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

Why it works: `backward` accumulates. The sum of `A` microbatches' scaled gradients is the gradient of the average loss.

**When it is exactly equivalent to one big batch:**

- every microbatch has the same number of loss terms (same batch size, same masking), and
- the loss is a mean over those terms, and
- you divide by `A`.

Then mean-of-`A`-means equals the mean over the union.

**When it is not:**

- **Variable-length sequences with a token-level loss.** Each microbatch divides by its own token count, so the mean of means gives every microbatch equal weight. With token counts 2, 10, 4, 4 the naive weights are 25% each but the true weights are 10%, 50%, 20%, 20%. The long microbatch is underweighted. This is the bug Unsloth and Hugging Face documented for LLM finetuning: the accumulated loss is higher than the full-batch loss and training is worse ([Unsloth](https://unsloth.ai/blog/gradient), [HF blog](https://huggingface.co/blog/gradient_accumulation)). Fix in section 7.
- **The last window is partial.** If `len(loader) % A != 0`, the final step is taken with fewer microbatches; if you divided every one by `A`, the gradients are under-scaled. Drop the remainder, or rescale by `A / n_micro` for that window.
- **BatchNorm.** Each microbatch normalizes with its own batch statistics, so even the forward pass differs from a big batch. LayerNorm and RMSNorm do not have this problem. If it matters: sync BN, a bigger microbatch, or a norm that does not depend on the batch.
- **Metrics.** Weight each microbatch's loss by its sample or token count, exactly as in section 3.

**DDP.** With data parallelism the all-reduce fires on every `backward` by default, so accumulation multiplies communication. Wrap all but the last microbatch in `model.no_sync()`:

```python
from contextlib import nullcontext
with nullcontext() if (i + 1) % A == 0 else model.no_sync():
    loss.backward()
```

**Scheduler.** Step once per optimizer step, never per microbatch.

**Memory.** A microbatch's activations are freed by its own backward; only gradients and optimizer state persist. So accumulation trades compute efficiency (smaller matmuls) for memory, and it does not multiply activation memory by `A`.

**Effective batch size** is `B_micro × A × world_size`. Write it down; every lr decision depends on it.

Sources: [Accelerate gradient accumulation](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation).

## 7. Gradient accumulation with custom loss scaling

The invariant is simple and worth stating exactly:

> After the accumulation window, `.grad` must equal the gradient of the full-batch loss `L`. Since `backward` adds, the per-microbatch scales `s_i` must satisfy `Σ s_i · L_i = L` (and therefore `Σ s_i · ∇L_i = ∇L`).

`L_i` is a scalar loss for microbatch `i`. `s_i` is whatever you multiply it by before `backward`. `loss / A` is the special case `s_i = 1/A` with equal-sized, equally-weighted microbatches.

### Token-normalized language-model loss

Per microbatch you have `loss_sum_i` (cross-entropy with `reduction="sum"` over non-ignored tokens) and `n_i` tokens. The full-window loss is

`L = Σ loss_sum_i / Σ n_i = Σ loss_sum_i / N`.

So scale each microbatch by `1/N`, not `1/(A·n_i)`:

```python
N = total_tokens_in_window          # precomputed, or the fixed token budget
optimizer.zero_grad()
for i, (x, y) in enumerate(window):
    logits = model(x)
    loss_sum = F.cross_entropy(logits, y, reduction="sum", ignore_index=-100)
    (loss_sum / N).backward()
```

If you only know `n_i` at runtime, `(loss_sum_i / n_i) * (n_i / N)` is the same thing: normalize by the microbatch, then reweight to the window. The naive `(loss_sum_i / n_i) / A` is what everyone writes first, and it is wrong unless all `n_i` are equal.

The same shape applies to any weighted loss: with per-sample weights `w_j` and `L = Σ w_j l_j / Σ w_j`, use `s_i = (Σ_{j∈i} w_j) / (Σ_all w_j)`. For multi-task losses, normalize each task by its own count before adding task weights.

### AMP: keep the scale, unscale once

With `torch.amp` the scaler multiplies the loss by a dynamic factor `S` to keep fp16 gradients out of the underflow range ([Mixed Precision Training, arXiv:1710.03740](https://arxiv.org/abs/1710.03740)):

```python
scaler = torch.amp.GradScaler(device_type)
optimizer.zero_grad(set_to_none=True)
for i, (x, y) in enumerate(loader):
    with torch.autocast(device_type, dtype=torch.float16):
        loss = criterion(model(x), y)
    scaler.scale(loss / A).backward()          # gradients stay scaled by S
    if (i + 1) % A == 0:
        scaler.unscale_(optimizer)             # once, after the last microbatch
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)                 # skips the step on inf/nan
        scaler.update()                       # adjusts S
        optimizer.zero_grad(set_to_none=True)
```

Rules that follow from how the scaler works:

- **Never unscale between microbatches.** `S` is a constant factor: the sum of scaled gradients is `S` times the true sum. Unscaling early divides the accumulated gradient again on the next `backward`.
- **Never call `unscale_` twice per step.** `scaler.step()` calls it internally if you did not; a second explicit call raises `RuntimeError`.
- **Clip after unscale and after all microbatches.** Clipping a scaled norm clips the wrong thing; clipping each microbatch clips the wrong norm.
- **`update()` once per optimizer step**, after `step` (it also runs when the step was skipped, to lower the scale).
- **If `step` is skipped (inf/nan), gradients are still there.** Always `zero_grad` afterwards, or the next window starts from poisoned gradients.
- **bfloat16 does not need a scaler** (same exponent range as fp32); fp16 does.

### Verify, do not trust

With a tiny model and one fixed batch, compare the accumulated gradients to a single full-batch backward:

```python
full = grad_of_loss_on_whole_batch()      # one backward, no accumulation
accum = grad_after_accumulation()         # same data, split into microbatches
assert torch.allclose(full, accum, atol=1e-6)
```

If that passes for a batch with unequal sequence lengths, your scaling is right. If it fails, the ratio `full.norm() / accum.norm()` tells you which side is off.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four microbatches with 2, 10, 4 and 4 tokens. The naive mean of means gives each 25 percent. Weighting by tokens gives 10, 50, 20 and 20 percent.">
<text class="h" x="20" y="22">What each microbatch is worth in the average</text>
<text class="s m" x="20" y="42">token counts 2, 10, 4, 4 · 20 tokens in the window</text>
<text class="s wa" x="20" y="66">naive: loss / A</text>
<text class="s mono m" x="160" y="90" text-anchor="end">mb 1</text>
<text class="s mono m" x="160" y="112" text-anchor="end">mb 2</text>
<text class="s mono m" x="160" y="134" text-anchor="end">mb 3</text>
<text class="s mono m" x="160" y="156" text-anchor="end">mb 4</text>
<rect class="bxw" x="170" y="78" width="75" height="16"/>
<text class="s mono wa" x="253" y="91">25%</text>
<rect class="bxw" x="170" y="100" width="75" height="16"/>
<text class="s mono wa" x="253" y="113">25%</text>
<rect class="bxw" x="170" y="122" width="75" height="16"/>
<text class="s mono wa" x="253" y="135">25%</text>
<rect class="bxw" x="170" y="144" width="75" height="16"/>
<text class="s mono wa" x="253" y="157">25%</text>
<path class="gr" d="M20,174 H460"/>
<text class="s ok" x="20" y="196">token-true: sum / N</text>
<text class="s mono m" x="160" y="218" text-anchor="end">mb 1</text>
<text class="s mono m" x="160" y="240" text-anchor="end">mb 2</text>
<text class="s mono m" x="160" y="262" text-anchor="end">mb 3</text>
<text class="s mono m" x="160" y="284" text-anchor="end">mb 4</text>
<rect class="bxo" x="170" y="206" width="30" height="16"/>
<text class="s mono ok" x="208" y="219">10%</text>
<rect class="bxo" x="170" y="228" width="150" height="16"/>
<text class="s mono ok" x="328" y="241">50%</text>
<rect class="bxo" x="170" y="250" width="60" height="16"/>
<text class="s mono ok" x="238" y="263">20%</text>
<rect class="bxo" x="170" y="272" width="60" height="16"/>
<text class="s mono ok" x="238" y="285">20%</text>
</svg>
<figcaption>Mean of means gives every microbatch 25%. The correct average weights each microbatch by its token count: 10, 50, 20, 20%.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Four microbatches accumulate scaled gradients. Once per optimizer step the gradients are unscaled, clipped, stepped and the scale is updated.">
<text class="h" x="20" y="22">AMP + accumulation: one unscale per step</text>
<rect class="bx" x="30" y="42" width="80" height="28" rx="4"/>
<text class="s mono" x="70" y="60" text-anchor="middle">mb 1</text>
<rect class="bx" x="140" y="42" width="80" height="28" rx="4"/>
<text class="s mono" x="180" y="60" text-anchor="middle">mb 2</text>
<rect class="bx" x="250" y="42" width="80" height="28" rx="4"/>
<text class="s mono" x="290" y="60" text-anchor="middle">mb 3</text>
<rect class="bxa" x="360" y="42" width="80" height="28" rx="4"/>
<text class="s mono" x="400" y="60" text-anchor="middle">mb 4</text>
<text class="s m" x="240" y="90" text-anchor="middle">each: scaler.scale(loss / A).backward()</text>
<rect class="bxw" x="30" y="104" width="410" height="14" rx="2"/>
<text class="s wa" x="30" y="136">gradients stay scaled by S for the whole window</text>
<rect class="bxo" x="30" y="170" width="86" height="26" rx="4"/>
<text class="s mono" x="73" y="187" text-anchor="middle">unscale_</text>
<rect class="bx" x="130" y="170" width="70" height="26" rx="4"/>
<text class="s mono" x="165" y="187" text-anchor="middle">clip</text>
<rect class="bx" x="214" y="170" width="70" height="26" rx="4"/>
<text class="s mono" x="249" y="187" text-anchor="middle">step</text>
<rect class="bx" x="298" y="170" width="74" height="26" rx="4"/>
<text class="s mono" x="335" y="187" text-anchor="middle">update</text>
<rect class="bx" x="386" y="170" width="84" height="26" rx="4"/>
<text class="s mono" x="428" y="187" text-anchor="middle">zero_grad</text>
<text class="s m" x="30" y="212">once per optimizer step, after the last microbatch</text>
</svg>
<figcaption>Every microbatch backprops a scaled loss; the scale is removed once, then clipping, the optimizer step, the scale update and zeroing happen together.</figcaption>
</figure>

## 8. Inference: two switches, not one

People say "switch to inference mode" as if it were one thing. It is two independent switches:

- **Switch 1, module mode:** `model.train()` or `model.eval()`. Changes *what the layers do* (dropout, batch norm).
- **Switch 2, grad mode:** gradients on, `torch.no_grad()`, or `torch.inference_mode()`. Changes *what autograd records*.

All four combinations exist:

| module mode | grad mode | what it means |
|---|---|---|
| `train()` | on | training: dropout on, BN batch stats updated, graph built |
| `eval()` | on | validation that needs gradients: saliency maps, adversarial examples, some metrics |
| `eval()` | off (`no_grad` / `inference_mode`) | standard validation and inference |
| `train()` | off | freezing/probing: dropout **still on**, BN stats **still updated** |

The last row is the trap. `requires_grad_(False)` or `no_grad` does not put the model in eval mode, and `eval()` does not freeze parameters. They are orthogonal.

The bugs this causes:

- **`no_grad()` without `eval()`**: the numbers look plausible and are wrong. Dropout is active, and batch norm updates its running stats from validation data (and normalizes with batch stats). This silently degrades the model.
- **`eval()` without `no_grad()`**: correct numbers, but the graph is built and thrown away: wasted memory and 10–30% time.
- **Forgetting to restore `train()`**: training continues with dropout off and BN frozen.
- **Reusing inference tensors later**: `RuntimeError: Inference tensors cannot be saved for backward`. Tensor created under `inference_mode` is not usable in a later autograd region; clone it outside if you need it.

`model.eval()` is not a context manager: nothing restores it for you. `no_grad` and `inference_mode` are context managers (and thread-local). Save `model.training` and restore it, as in the `evaluate` helper above.

For pure inference (serving, benchmark), use `eval()` + `inference_mode()`. For validation inside training, `eval()` + `no_grad()` is the safe default; `inference_mode` is fine too unless you plan to reuse the outputs in a backward pass.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two by two matrix of module mode and gradient mode. Training is train mode with gradients. Inference is eval mode without gradients. Train mode without gradients still updates batch norm and keeps dropout on.">
<text class="h" x="20" y="22">Two switches, four states</text>
<text class="s m" x="215" y="48" text-anchor="middle">grad on</text>
<text class="s m" x="375" y="48" text-anchor="middle">grad off</text>
<text class="s mono m" x="120" y="95" text-anchor="end">train()</text>
<text class="s mono m" x="120" y="185" text-anchor="end">eval()</text>
<rect class="bxa" x="140" y="60" width="150" height="70" rx="5"/>
<text class="s mono" x="215" y="86" text-anchor="middle">training</text>
<text class="s m" x="215" y="106" text-anchor="middle">the loop</text>
<rect class="bxw" x="300" y="60" width="150" height="70" rx="5"/>
<text class="s mono" x="375" y="86" text-anchor="middle">frozen / probe</text>
<text class="s m" x="375" y="106" text-anchor="middle">dropout ON</text>
<text class="s m" x="375" y="122" text-anchor="middle">BN updates</text>
<rect class="bx" x="140" y="150" width="150" height="70" rx="5"/>
<text class="s mono" x="215" y="176" text-anchor="middle">gradient val</text>
<text class="s m" x="215" y="196" text-anchor="middle">saliency maps</text>
<text class="s m" x="215" y="212" text-anchor="middle">adversarial</text>
<rect class="bxo" x="300" y="150" width="150" height="70" rx="5"/>
<text class="s mono" x="375" y="176" text-anchor="middle">inference</text>
<text class="s m" x="375" y="196" text-anchor="middle">no graph</text>
<text class="s m" x="375" y="212" text-anchor="middle">fixed stats</text>
</svg>
<figcaption>Module mode and grad mode are independent. The dangerous cell is train mode with gradients off: dropout stays on and batch norm keeps updating.</figcaption>
</figure>

## Sources

- PyTorch: [training tutorial](https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html), [torch.optim](https://docs.pytorch.org/docs/stable/optim.html), [Optimizer.zero_grad](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html), [clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html), [LRScheduler](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LRScheduler.html), [CosineAnnealingLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html), [OneCycleLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html), [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html), [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), [inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html), [autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html), [BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html), [TensorBoard tutorial](https://docs.pytorch.org/tutorials/intermediate/tensorboard_tutorial.html)
- Hugging Face: [Accelerate gradient accumulation](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation), [Fixing gradient accumulation](https://huggingface.co/blog/gradient_accumulation)
- [Unsloth: gradient accumulation fixes](https://unsloth.ai/blog/gradient)
- [Karpathy, A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/), [CS231n training notes](https://cs231n.github.io/neural-networks-3/)
- [TorchMetrics](https://lightning.ai/docs/torchmetrics/stable/)
- Papers: [Attention Is All You Need 1706.03762](https://arxiv.org/abs/1706.03762), [Pre-LN 2002.04745](https://arxiv.org/abs/2002.04745), [SGDR 1608.03983](https://arxiv.org/abs/1608.03983), [CLR 1506.01186](https://arxiv.org/abs/1506.01186), [Super-Convergence 1708.07120](https://arxiv.org/abs/1708.07120), [Mixed Precision 1710.03740](https://arxiv.org/abs/1710.03740), [gradient clipping 1211.5063](https://arxiv.org/abs/1211.5063), [BatchNorm 1502.03167](https://arxiv.org/abs/1502.03167), [Adam 1412.6980](https://arxiv.org/abs/1412.6980), [AdamW 1711.05101](https://arxiv.org/abs/1711.05101)
