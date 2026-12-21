# 202 — Debugging & Stability

**Part:** 05 Deep Learning › Making Training Work
**Status:** done
**Covers:** the landscape you are navigating, the single-batch overfit test, a systematic debugging flow, NaN loss, numerical precision, reading loss curves, silent bugs, initialization, training instability, and hyperparameter transfer.

## The short version

Most training failures are bugs, not bad hyperparameters. A network that cannot fit one batch has a broken data path, a broken loss, broken gradients, or a broken optimizer hookup. Tune nothing until it can.

Debugging is therefore a search over a small ordered list of suspects, not a random walk over hyperparameters:

1. what the model actually sees (data),
2. what the loss actually is (loss at init, loss for one batch),
3. where the gradients actually flow (per-layer norms),
4. what the architecture actually does (logits in, logits out),
5. whether the numbers actually survive (NaN, inf, precision).

Each step is cheap and each step eliminates a whole class of bugs. This note turns that order into a working playbook and connects each claim to a primary source.

## The landscape you're navigating

A network with *n* parameters defines a loss surface in *n+1* dimensions: *n* for the weights, one for the loss. Our intuition is trained on 2D pictures, and it fails in the high-dimensional case.

### Saddle points, not local minima

A **critical point** is a place where the gradient is zero. A local minimum curves up in every direction. A **saddle point** curves up in some directions and down in others. In two dimensions a saddle is a rare mountain pass. In millions of dimensions it is the normal case: for each direction the curvature is roughly as likely to be up as down, so a random critical point is a true minimum only when all *n* directions happen to curve up. That gives a rough probability of about `2^-n`, which is astronomically small for a 5-million-parameter model. This is a counting intuition, not a theorem, but it explains why the picture matches practice.

Dauphin et al. (2014) made the argument carefully: the deeper difficulty in high-dimensional non-convex optimization is the proliferation of **saddle points**, not local minima. Saddle points sit on high-error plateaus, which makes them look like bad minima and slows gradient descent dramatically. Their proposed fix is a second-order step that moves *away* from directions of negative curvature (saddle-free Newton). Momentum helps for the same reason: velocity carries the optimizer through a region where the gradient nearly vanishes.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Loss against weights. The sharp minimum is a narrow deep pit. The flat minimum is a wide shallow basin. The solid train curve is low in both; the dashed test curve (shifted data) rises far at the sharp pit but stays close in the flat basin.">
<path class="ln" d="M40,20 V190 H460"/>
<text class="s m" x="46" y="16">loss</text>
<text class="s m" x="460" y="206" text-anchor="end">weights →</text>
<path class="la" d="M50,55 C80,55 105,58 118,76 C126,90 128,168 140,168 C152,168 154,90 162,76 C178,58 200,56 250,58 C285,60 300,66 315,104 C325,132 330,146 340,146 C352,146 360,128 370,104 C385,68 405,58 450,56"/>
<path class="ln dash" d="M50,58 C80,58 105,60 118,80 C126,92 128,96 140,96 C152,96 154,92 162,80 C178,62 200,58 250,60 C285,62 300,68 315,106 C325,134 330,148 340,148 C352,148 360,130 370,106 C385,70 405,60 450,58"/>
<circle class="fa" cx="140" cy="168" r="4"/>
<circle class="fa" cx="340" cy="146" r="4"/>
<text class="s wa" x="150" y="112">test jumps</text>
<text class="s ok" x="350" y="132">test stays</text>
<path class="la" d="M50,220 H80"/><text class="s" x="86" y="224">train</text>
<path class="ln dash" d="M180,220 H210"/><text class="s" x="216" y="224">test, shifted data</text>
</svg>
<figcaption>The same data shift is expensive at a sharp minimum and cheap at a flat one, even though both look like good minima on the training curve.</figcaption>
</figure>

### Sharp versus flat minima

Low-loss regions are not equal. Keskar et al. (2017) showed that **sharp minima** (loss rises fast when weights move) usually generalize worse, and **flat minima** (weights can wiggle without much loss change) usually generalize better. The intuition is robustness: a sharp solution is tuned to the training set down to the last decimal, so a small distribution shift throws it out of the pit.

Batch size connects directly here. Small-batch SGD adds noise to the gradient estimate, and that noise acts as an implicit regularizer: it kicks the optimizer out of narrow pits and leaves it in broad ones. Large-batch training has more precise gradients, so it settles into whatever narrow valley it finds. That is why naively scaling the learning rate with batch size often hurts generalization even when the training loss is fine.

### Architecture and optimizer reshape the surface itself

The landscape is not a fixed fact of nature. Li et al. (2018) visualized real networks and found that plain deep networks such as VGG have chaotic surfaces with sharp peaks and useless flat regions, while adding **skip connections** (ResNet) produces much smoother, almost convex-looking surfaces. That is a strong reason ResNets train more easily than same-depth VGGs: skip connections do not merely "help gradients", they change the optimization problem.

Garipov et al. (2018) found **mode connectivity**: independently trained networks (same architecture, different seeds) reach solutions connected by simple low-loss curves. Good solutions are not isolated pockets; they sit on a connected manifold. Practically, that means many starts can reach good solutions, and it enables fast ensembling along the connecting path.

If flatness generalizes better, you can optimize for it directly. **Sharpness-Aware Minimization** (SAM, Foret et al. 2021) minimizes the worst-case loss in a small ball around the current weights: climb to the worst neighbor, then take a gradient step there. It costs roughly two forward-backward passes per step, and it improved generalization across CIFAR-10, CIFAR-100, ImageNet and fine-tuning in the original paper.

### Warmup: why starting high is dangerous

At initialization the weights are random and the gradients are large but uninformative. A large learning rate applied to those gradients can fling the model into a bad region; the loss spikes, gradients grow, and the run dies. **Warmup** starts with a tiny learning rate and raises it over the first few hundred or thousand steps. Goyal et al. (2017) used exactly this to make very large minibatch training work (up to 8192 images on ImageNet), together with the linear learning-rate scaling rule. Warmup matters most for transformers and for networks without skip connections.

> **Key insight.** Debugging a stubborn network often means making the landscape easier (skip connections, normalization, warmup, smaller batch, better init) rather than searching the same bad landscape harder.

## The single-batch overfit test: your first debugging move

Karpathy's recipe calls it "overfit one batch", and it is the first thing to do after the data and the training skeleton are in place: take one batch of a few examples, raise capacity until the model can drive the loss to its minimum, and only then move on. If the model cannot memorize a handful of examples, nothing downstream is trustworthy.

A practical version for a classifier:

- freeze **one** batch (same tensors every step),
- turn off augmentation, dropout and weight decay for the test,
- use a sane optimizer (Adam at its default `1e-3` is a good start),
- run 500 to 1000 steps,
- expect the loss to fall toward zero and accuracy to reach 1.0.

For binary cross-entropy, a random model starts at `-log(1/2) = 0.693`. For 10 classes it starts at `-log(1/10) = 2.303`. After 500 steps on a batch of 32 the loss should be well under 0.01 for a healthy model.

```python
model.train()
inputs, labels = next(iter(train_loader))  # freeze ONE batch
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

for step in range(500):
    optimizer.zero_grad()
    loss = criterion(model(inputs), labels)
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        acc = (model(inputs).argmax(1) == labels).float().mean()
        print(step, loss.item(), acc.item())
# pass: loss near 0, acc 1.0. Anything else is a bug, not a tuning problem.
```

Why is this a valid gate? Because these models are extremely expressive. Zhang et al. (2017) trained standard image classifiers to fit a *random* labeling of the training set, and even completely random pixels, with no change in test error on the real labels. If a network can memorize noise, failing to memorize 32 real examples says almost nothing about capacity and a lot about a broken pipeline.

### What the failure shape tells you

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four one-batch loss curves. Healthy falls to near zero. Stuck stays flat at the initial loss. Plateau falls then flattens well above zero. NaN or oscillates jumps around and blows up.">
<text class="h ok" x="20" y="20">Healthy</text>
<path class="ln" d="M30,30 V120 H225"/>
<path class="lo" d="M35,40 C80,110 120,114 215,115"/>
<text class="s ok" x="30" y="136">reaches ~0</text>
<text class="h wa" x="250" y="20">Stuck</text>
<path class="ln" d="M260,30 V120 H455"/>
<path class="lw" d="M265,45 C300,42 320,48 340,44 C370,40 400,46 445,44"/>
<text class="s wa" x="260" y="136">flat at log C</text>
<text class="h wa" x="20" y="168">Plateau</text>
<path class="ln" d="M30,178 V268 H225"/>
<path class="lw" d="M35,188 C70,230 100,236 125,236 C160,236 190,236 215,236"/>
<text class="s wa" x="30" y="284">stops above 0</text>
<text class="h wa" x="250" y="168">NaN or oscillates</text>
<path class="ln" d="M260,178 V268 H455"/>
<path class="lw" d="M265,240 L285,258 L305,235 L325,262 L345,230 L365,252 L385,220 L405,240 L425,200 L445,185"/>
<text class="s wa" x="250" y="284">blows up</text>
</svg>
<figcaption>Only the first shape passes. Each other shape points at a different class of bug, before you touch a single hyperparameter.</figcaption>
</figure>

| Shape | Likely cause | First check |
|---|---|---|
| Flat at `log C` | no gradient flow, detached tensor, optimizer not connected, wrong loss for the output | `param.grad is None`, `requires_grad`, optimizer param list |
| Falls, then plateaus high | label/input mismatch, tokenization losing information, capacity genuinely too small | decode inputs back to text, print labels next to them |
| NaN or inf immediately | division by zero, `log(0)`, `sqrt(0)` in a custom layer, absurd learning rate | run with `detect_anomaly()` |
| Wild oscillation, no convergence | learning rate too high for this model, or shuffled labels | lower LR 10x, then check label alignment again |

## A systematic debugging flow

Once the one-batch test passes (or while figuring out why it fails), work in the order of most likely bugs. Random hyperparameter changes are gambling; this order is a decision tree.

### Step 1: inspect the data pipeline

Most "model bugs" are data bugs. Print what the model *actually* receives, not what you think it receives:

```python
inputs, labels = next(iter(train_loader))
print(inputs.shape, inputs.dtype, inputs.min(), inputs.max())
print(labels.shape, labels.dtype, labels[:10])
for i in range(3):
    print(labels[i].item(), tokenizer.decode(inputs[i].tolist())[:200])
```

Things this catches, all of which are common: every token became `UNK` because the tokenizer vocabulary did not match; padding tokens were not masked and polluted the hidden state; labels start at 1 instead of 0; sequences were truncated to 10 tokens when the average is 200; `shuffle=True` shuffled inputs but the labels tensor was shuffled separately. The last one cost me two days once: the loss sat at exactly `2.303` for a 10-class problem, which is `-log(1/10)`, the signature of a model that is guessing. The overfit test would have found it in 30 seconds.

### Step 2: verify the expected initial loss

At initialization the predictions should be roughly uniform, so the expected cross-entropy is `-log(1/C) = log C`:

| Classes | Expected initial loss |
|---|---|
| 2 | 0.693 |
| 10 | 2.303 |
| 100 | 4.605 |
| 1000 | 6.908 |
| 30,000 (LM vocab) | 10.31 |

Much lower than expected means the model already has a class bias before training: a leak, or a badly initialized last-layer bias. Much higher means the loss computes something unexpected. I once saw 47.0 on a 10-class problem because the model applied `softmax` and then `CrossEntropyLoss` applied `log_softmax` again. `CrossEntropyLoss` expects raw logits and is exactly `LogSoftmax` followed by `NLLLoss`; feeding it probabilities is a valid loss with a distorted landscape.

### Step 3: the learning-rate finder

Leslie Smith's LR range test (Smith 2017) replaces guessing with a sweep: start at a tiny LR (`1e-7`), multiply it by a constant factor each batch up to a large value (`1.0` or `10`), and plot the smoothed loss against the LR on a log axis. The good region is roughly ten times below the LR where the loss is lowest, before divergence sets in.

Two caveats. The best LR still depends on batch size, model size and warmup, so the finder gives a range, not a final answer. And with Adam the picture is flatter than with SGD: `1e-3` is a reasonable default (PyTorch's Adam default), and the finder mostly tells you when you are an order of magnitude off.

### Step 4: gradient health checks

If the model trains but something feels wrong (stagnant loss, slow convergence, a layer that never learns), inspect gradients directly after `backward()` and before `step()`:

```python
for name, p in model.named_parameters():
    g = p.grad
    if g is None:
        print(f"{name}: NO GRADIENT"); continue
    print(f"{name}: |g|={g.norm():.2e} |p|={p.norm():.2e} "
          f"ratio={g.norm()/(p.norm()+1e-12):.1e}")
```

- **NO GRADIENT** means the parameter is disconnected from the loss: frozen with `requires_grad=False`, or the graph was cut by `.detach()`, `.item()` or `.numpy()` on an intermediate tensor.
- **Near-zero norms in early layers** but healthy later layers means vanishing gradients: the signal dies on the way back.
- **Wildly different norms across layers** (1e-8 early, 1e+3 late) calls for better initialization, normalization, or clipping.
- The **ratio** `‖g‖/‖p‖` is more informative than either number alone: if it is far above 1 the update is larger than the parameter itself, which is an instability warning. Healthy ratios are typically `1e-4` to `1e-1`.

### Step 5: architecture bugs, starting with the double softmax

The double softmax deserves its own subsection because it is silent, it is common, and it produces a model that *does* learn, just badly.

`nn.CrossEntropyLoss` expects **raw logits**: it applies `log_softmax` and then `nll_loss` internally. If the model ends with `nn.Softmax()`, the softmax runs twice. The loss is still mathematically valid and gradients still flow, but the probabilities are squashed into `[0,1]` before the second softmax, so the true class can never get a high probability and the loss can never get low: even logits `[100, 0]` give a probability of at most about 0.73. The model plateaus around, say, 82% accuracy where 91% is achievable, and you blame capacity or hyperparameters.

The fix is one line: return the logits from `forward()` and let the loss do the normalization.

A related architecture check comes from Karpathy: use backprop to chart dependencies. Set the loss to something trivial (the sum of outputs for example *i*), run backward to the input, and verify that only input *i* receives a nonzero gradient. This catches `view`/`transpose` mix-ups that silently mix information across the batch dimension: the model still trains, because it learns to ignore the leaked information, but it is worse than it looks.

### Step 6: anomaly detection

When manual checks fail and NaN or strange values remain, PyTorch has a nuclear option:

```python
with torch.autograd.detect_anomaly():
    logits = model(inputs)
    loss = criterion(logits, labels)
    loss.backward()   # raises with the forward traceback of the bad op
```

`detect_anomaly` instruments autograd so that a backward computation producing NaN raises an error, and it prints the traceback of the forward operation that created the failing function. The PyTorch source is explicit that this mode "will increase the runtime and should only be enabled for debugging". Run it on a few suspicious batches, find the op, fix it, remove it.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A six-step debugging ladder: data, initial loss, learning-rate finder, gradient health, architecture, anomaly detection. Arrows go down the ladder; a note says most bugs are found in the first two steps.">
<defs><marker id="t202f3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="90" y="10" width="300" height="38" rx="6"/><text x="240" y="34" text-anchor="middle">1. data: shapes, dtypes, decode, labels</text>
<rect class="bxa" x="90" y="58" width="300" height="38" rx="6"/><text x="240" y="82" text-anchor="middle">2. loss at init = log C?</text>
<rect class="bx" x="90" y="106" width="300" height="38" rx="6"/><text x="240" y="130" text-anchor="middle">3. learning-rate finder</text>
<rect class="bx" x="90" y="154" width="300" height="38" rx="6"/><text x="240" y="178" text-anchor="middle">4. per-layer gradient norms</text>
<rect class="bx" x="90" y="202" width="300" height="38" rx="6"/><text x="240" y="226" text-anchor="middle">5. architecture: double softmax?</text>
<rect class="bx" x="90" y="250" width="300" height="38" rx="6"/><text x="240" y="274" text-anchor="middle">6. detect_anomaly()</text>
<path class="ln" d="M240,48 V56" marker-end="url(#t202f3a)"/>
<path class="ln" d="M240,96 V104" marker-end="url(#t202f3a)"/>
<path class="ln" d="M240,144 V152" marker-end="url(#t202f3a)"/>
<path class="ln" d="M240,192 V200" marker-end="url(#t202f3a)"/>
<path class="ln" d="M240,240 V248" marker-end="url(#t202f3a)"/>
<text class="s m" x="240" y="312" text-anchor="middle">most bugs are found in steps 1 and 2</text>
</svg>
<figcaption>Cheapest checks first. Each rung eliminates a whole class of bugs, so you never debug blind.</figcaption>
</figure>

## Debugging playbook

The same knowledge as a lookup table, in the order I actually use it:

| Symptom | First check | Usual cause |
|---|---|---|
| Loss never moves from `log C` | one-batch test, `p.grad` | detached tensor, frozen params, optimizer not wired, double softmax |
| Loss falls then plateaus high | decode a batch, print labels | label/input mismatch, truncation, tokenizer mismatch |
| Loss goes NaN | `detect_anomaly()`, input stats | `log(0)`, `sqrt(0)`, division by zero, fp16 overflow |
| Loss oscillates or diverges | LR, scheduler, labels | LR too high, shuffled labels, warmup missing |
| Train good, validation bad | `model.eval()` | dropout still on, BatchNorm using batch stats, augmentation on validation |
| Validation loss noisy between epochs | validation transforms | random augmentation applied to validation data |
| OOM after N steps | do you store `loss` tensors? | computation graph kept alive by a list of losses |
| One layer never learns | gradient norms per layer | frozen layer, dead ReLU, vanishing gradient |
| Accuracy ceiling below expectation | logits or probabilities? | double softmax, wrong loss, wrong metric |
| Results differ between identical runs | seeds, workers, cudnn | nondeterminism, see below |

## Putting it all together: a debugging checklist

**Before training starts**

1. Print a few samples, decode token IDs, and check that labels match content. Check shapes, dtypes and value ranges.
2. Print a parameter audit: name, shape, `requires_grad`, total and trainable counts. Confirm the optimizer sees every trainable parameter.
3. Compute the loss on one batch and compare it with `log C`.
4. Run the single-batch overfit test until the loss is near zero.

**During training**

5. Log the loss per batch, not per epoch. Epoch averages hide the batch that spiked 100x.
6. Log the global gradient norm every step and per-layer norms periodically.
7. Clip gradients and log the clip rate.
8. Call `model.eval()` for validation and `model.train()` afterwards, every time.
9. Log `loss.item()`, never the loss tensor itself.
10. Keep training and validation transforms separate.

**When things go wrong**

11. NaN loss: add epsilon guards, verify mixed-precision scaling, then use `detect_anomaly()` to find the op.
12. Loss plateau: run the LR finder, confirm the optimizer and scheduler are stepping, confirm every layer has a nonzero gradient.
13. Validation diverges while training falls: overfitting. Add data, augmentation, dropout or weight decay, or stop earlier.
14. Both losses high: underfitting. Raise capacity or LR, train longer.
15. Runs differ: seed every RNG, set deterministic flags, seed DataLoader workers, and accept that cross-machine bitwise equality is not attainable.

## NaN loss: causes, mechanisms and fixes

NaN is the training equivalent of a kernel panic. Everything looks fine, then every number is NaN and the run is dead. It usually happens at hour 47 of 48.

### How NaN spreads

NaN rarely starts everywhere. It starts in one operation, then propagates through the graph:

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="A chain from one outlier or mislabeled batch to a loss spike, a gradient spike, an oversized update, an activation overflow to infinity, infinity minus infinity giving NaN, and every weight becoming NaN. Side notes mark where clipping, where the fp16 limit applies, and where a checkpoint restore is needed.">
<defs><marker id="t202f4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="40" y="10" width="220" height="34" rx="6"/><text class="s" x="150" y="32" text-anchor="middle">outlier or mislabeled batch</text>
<rect class="bx" x="40" y="56" width="220" height="34" rx="6"/><text class="s" x="150" y="78" text-anchor="middle">loss spikes</text>
<rect class="bx" x="40" y="102" width="220" height="34" rx="6"/><text class="s" x="150" y="124" text-anchor="middle">gradients spike</text>
<rect class="bxa" x="40" y="148" width="220" height="34" rx="6"/><text class="s" x="150" y="170" text-anchor="middle">update overshoots</text>
<rect class="bxw" x="40" y="194" width="220" height="34" rx="6"/><text class="s" x="150" y="216" text-anchor="middle">activations overflow → inf</text>
<rect class="bxw" x="40" y="240" width="220" height="34" rx="6"/><text class="s" x="150" y="262" text-anchor="middle">inf − inf → NaN</text>
<rect class="bxw" x="40" y="286" width="220" height="34" rx="6"/><text class="s" x="150" y="308" text-anchor="middle">every weight is NaN</text>
<path class="ln" d="M150,44 V54" marker-end="url(#t202f4a)"/>
<path class="ln" d="M150,90 V100" marker-end="url(#t202f4a)"/>
<path class="ln" d="M150,136 V146" marker-end="url(#t202f4a)"/>
<path class="ln" d="M150,182 V192" marker-end="url(#t202f4a)"/>
<path class="ln" d="M150,228 V238" marker-end="url(#t202f4a)"/>
<path class="ln" d="M150,274 V284" marker-end="url(#t202f4a)"/>
<text class="s ok" x="276" y="170">clip here: cap the step</text>
<text class="s wa" x="276" y="216">fp16 max is 65,504</text>
<text class="s wa" x="276" y="262">inf − inf is NaN</text>
<text class="s ok" x="276" y="308">restore a checkpoint</text>
<text class="s m" x="240" y="348" text-anchor="middle">one bad batch is enough; the NaN spreads in one or two steps</text>
</svg>
<figcaption>NaN is an infection, not an event. The only reliable cure is prevention (clipping, scaling) plus a recent checkpoint.</figcaption>
</figure>

The typical chain: a bad batch produces an unusually large loss, the loss produces large gradients, the gradients produce a huge weight update, the updated weight produces an activation overflow (inf), and `inf - inf` becomes NaN. From there `NaN * anything = NaN`, so every parameter is poisoned within a step or two.

### Where it comes from

| Source | Mechanism | Fix |
|---|---|---|
| `log(0)` | `-inf`, then arithmetic with another infinity gives NaN | add epsilon, or use `log_softmax`/`logsumexp` |
| `sqrt(0)` | forward is fine, backward is `1/(2·sqrt(0)) = inf` | `sqrt(x + eps)` |
| `exp(large)` | overflows above about 88 in fp32, about 11 in fp16 | stable softmax / log-sum-exp |
| Division by zero | denominator is a computed norm or variance | clamp the denominator |
| fp16 overflow | max is 65,504; squaring 256 already overflows | mixed precision with `GradScaler`, keep reductions in fp32 |
| Huge LR | one step moves weights into a saturated region | lower LR, warmup |
| Bad batch | corrupted sample, absurd feature, wrong label | validate/skip the batch, log input stats |

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Log number line for fp16. The normal range runs from 6.1e-5 to 65,504. Below it values underflow to zero; above it they become infinity. A gradient of 1e-8 is lost, but after multiplying the loss by 65,536 it becomes 6.6e-4 and survives.">
<defs><marker id="t202f5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M40,120 H440"/>
<rect class="bxo" x="167.6" y="106" width="240.8" height="18" rx="0"/>
<text class="s" x="288" y="119" text-anchor="middle">fp16 normal range</text>
<text class="s m" x="167.6" y="100" text-anchor="middle">6.1e-5</text>
<text class="s m" x="408.4" y="100" text-anchor="middle">65,504</text>
<text class="s m" x="40" y="140">1e-9</text>
<text class="s m" x="146.7" y="140" text-anchor="middle">1e-5</text>
<text class="s m" x="280" y="140" text-anchor="middle">1e0</text>
<text class="s m" x="413.3" y="140" text-anchor="middle">1e5</text>
<text class="s wa" x="66.7" y="165" text-anchor="middle">1e-8 → 0</text>
<text class="s ok" x="195.1" y="165" text-anchor="middle">6.6e-4: kept</text>
<text class="s wa" x="100" y="188" text-anchor="middle">underflows</text>
<text class="s wa" x="424" y="188" text-anchor="middle">inf</text>
<circle class="fw" cx="66.7" cy="115" r="5"/>
<circle class="fo" cx="195.1" cy="115" r="5"/>
<path class="la" d="M66.7,108 C95,55 160,55 190,104" marker-end="url(#t202f5a)"/>
<text class="s ac" x="130" y="52" text-anchor="middle">× 2^16 = 65,536</text>
<text class="s m" x="240" y="216" text-anchor="middle">loss scaling lifts tiny gradients into the range fp16 can hold</text>
</svg>
<figcaption>FP16 has a narrow window. Scaling the loss before backward is what keeps small gradients from flushing to zero.</figcaption>
</figure>

### Epsilon guards

An epsilon is a band-aid over a singularity, and it is the right band-aid most of the time:

```python
log_prob  = torch.log(p + 1e-8)            # log(0) -> -inf
norm      = torch.sqrt(sum_sq + 1e-8)      # d/dx sqrt(x) at 0 is inf
unit      = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
attn      = torch.softmax(scores, dim=-1)  # not exp/sum(exp)
log_sum   = torch.logsumexp(scores, dim=-1)
```

Prefer the built-in stable op when one exists: `softmax` subtracts the max internally, `logsumexp` is explicitly "numerically stabilized" per the PyTorch docs, and `CrossEntropyLoss` already fuses `log_softmax` with the negative log-likelihood.

### Mixed precision and GradScaler

FP16 has a limited dynamic range, so small gradients underflow to zero and large ones overflow to inf. **Gradient scaling** multiplies the loss by a scale factor before `backward()`, which multiplies every gradient by the same factor, lifting small values into the representable range. Gradients are unscaled before the optimizer step.

PyTorch's `GradScaler` automates this. Its documented behavior:

- `scaler.scale(loss).backward()` computes scaled gradients.
- `scaler.step(optimizer)` unscales them; if any gradient is inf or NaN, the optimizer step is **skipped**, so the parameters are not corrupted.
- `scaler.update()` halves the scale on a skipped step and doubles it after `growth_interval` (2000 by default) consecutive clean steps.

The initial scale is `2^16 = 65536`. Both the mixed-precision paper (Micikevicius et al. 2018) and the PyTorch AMP docs describe the same two ingredients: an fp32 master copy of the weights, and loss scaling.

One trap: when you clip, do it after `scaler.unscale_(optimizer)` and before `scaler.step(optimizer)`, or you are clipping scaled gradients (the threshold effectively changes with the scale). And log the *unscaled* loss, not `scaler.scale(loss)`.

### Finding the op

When NaN appears and the source is unknown, bisect with `detect_anomaly`, not with guesses. A good pattern is to train normally, and when a non-finite loss appears, reload the last good checkpoint and re-run that exact batch inside `detect_anomaly()`. You get the traceback of the forward op that created the failing backward node, which is usually the answer.

## Numerical precision problems

### What floating point does not promise

IEEE 754 floats have limited precision (about 7 decimal digits for fp32, about 16 for fp64), and addition and multiplication are **not associative**. Reordering the same mathematical sum changes the bits. PyTorch's numerical accuracy notes are explicit that bitwise-identical results are not guaranteed for mathematically identical computations, across releases, commits or platforms, and that CPU and GPU can differ even with identical inputs.

This has concrete consequences you will meet:

- a batched matmul is not bitwise equal to a loop of per-element matmuls,
- `A.sum(-1)[0]` is not bitwise equal to `A[:,0].sum()`,
- an intermediate result can overflow even when the final answer would fit in the dtype,
- different backends (or the same backend with different reduction orders) can turn a finite input into inf or NaN.

The practical rule: compare losses with a tolerance, not with `==`; treat differences in the fourth decimal as noise unless you have controlled everything.

### The dtypes you train in

| dtype | exponent bits | significand bits | decimal digits | max finite | smallest normal |
|---|---|---|---|---|---|
| fp32 | 8 | 24 | ~7 | 3.40e38 | 1.18e-38 |
| fp16 | 5 | 11 | ~3-4 | 65,504 | 6.10e-5 |
| bf16 | 8 | 8 | ~2-3 | 3.39e38 | 1.18e-38 |

The table is why bf16 and fp16 fail differently. **bf16 has fp32's range but few digits**, so it overflows where fp32 does, but it rounds aggressively. **fp16 has more digits than bf16 but a tiny range**, so it underflows and overflows easily and needs loss scaling. That is also why bf16-pretrained models often cannot run under fp16 AMP: their gradients are outside fp16's range, and the scaler can end up below 1 (the PyTorch docs warn about exactly this).

Autocast exists because different ops want different dtypes: matrix multiplies and convolutions are fast in half precision, while reductions, norms, softmax, log and the loss need fp32's range. The AMP op list puts `softmax`, `log_softmax`, `cross_entropy`, `layer_norm`, `norm` and `sum` in the fp32 group, and `linear`, `mm` and convolutions in the half-precision group. That is the right split, and it is why you should not cast the whole model to fp16 by hand.

Two more range traps:

- **Epsilon in half precision.** In fp16 the gap between 1.0 and the next representable number is about `1e-3`, so `x + 1e-8` is exactly `x`. An epsilon guard only works if it is computed in fp32 or scaled to the tensor's magnitude. `1e-8` is smaller than fp16's smallest subnormal and flushes to zero entirely.
- **Exp overflow.** `exp(x)` overflows at `ln(65,504) ≈ 11.1` in fp16 and at `ln(3.40e38) ≈ 88.7` in fp32. Any hand-written softmax, sigmoid-free probability, or Gaussian term needs the max-subtraction trick before the exp.

### Stable formulas

The pattern is always the same: subtract the maximum before exponentiating.

```
softmax(x)_i = exp(x_i - max x) / sum_j exp(x_j - max x)
logsumexp(x) = max x + log(sum_j exp(x_j - max x))
log sigmoid(x) = -softplus(-x)
```

`torch.softmax`, `torch.logsumexp`, `F.log_softmax`, `F.cross_entropy` and `F.binary_cross_entropy_with_logits` all implement the stable form. Use them instead of writing the formula.

### Precision in the training loop

- Keep the optimizer state and the master weights in fp32.
- Keep the loss, the softmax and the norms in fp32.
- Do not compute a metric in fp16 and then compare it to a threshold.
- When accumulating a long sum (loss over an epoch), accumulate in Python floats or fp32, not fp16.
- Prefer `torch.isfinite(loss)` checks over `loss != loss` tricks, and log the scale when using AMP.

## Reading loss curves like an EKG

The loss curve is the model's EKG. Each pathology has a signature.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four loss panels: healthy train and validation falling with a small gap; overfitting with validation turning up; underfitting with both curves high and flat; a loss spike that recovers.">
<text class="h ok" x="20" y="20">Healthy</text>
<path class="ln" d="M30,30 V120 H225"/>
<path class="la" d="M35,40 C70,95 110,112 215,114"/>
<path class="ln dash" d="M35,38 C70,88 110,102 215,104"/>
<text class="s ok" x="30" y="136">small, steady gap</text>
<text class="h wa" x="250" y="20">Overfitting</text>
<path class="ln" d="M260,30 V120 H455"/>
<path class="la" d="M265,38 C300,95 340,112 445,113"/>
<path class="ln dash" d="M265,36 C300,80 330,85 350,84 C380,82 410,60 445,52"/>
<circle class="fw" cx="350" cy="84" r="4"/>
<text class="s wa" x="360" y="70">validation turns up</text>
<text class="h wa" x="20" y="168">Underfitting</text>
<path class="ln" d="M30,178 V268 H225"/>
<path class="la" d="M35,205 C80,215 140,218 215,219"/>
<path class="ln dash" d="M35,200 C80,210 140,213 215,214"/>
<text class="s wa" x="30" y="284">both high and flat</text>
<text class="h ac" x="250" y="168">Loss spike</text>
<path class="ln" d="M260,178 V268 H455"/>
<path class="lw" d="M265,225 C300,228 330,226 350,228 L356,205 L362,230 C390,232 420,228 445,226"/>
<circle class="fw" cx="356" cy="205" r="4"/>
<text class="s wa" x="368" y="200">bad batch</text>
<text class="s m" x="368" y="216">recovers with clipping</text>
</svg>
<figcaption>Four signatures to recognize at a glance: a stable gap, a validation upturn, two flat high curves, and a transient spike.</figcaption>
</figure>

| Shape | Diagnosis | First move |
|---|---|---|
| Train and val fall, gap small and stable | healthy | keep going |
| Train falls, val turns up (crossover) | overfitting | data, augmentation, dropout, weight decay, early stop |
| Both high and flat | underfitting | raise LR first, then capacity, then train longer |
| Test error falls, peaks, falls again with model size | double descent | do not assume the U-curve; keep scaling and re-measure |
| Train 100%, val at chance for a long time, then a jump | grokking | more patience, often more weight decay |
| Sudden spike then recovery | bad batch or LR event | clip, inspect the batch, keep the checkpoint |
| Oscillation between batches | LR too high | lower LR, add warmup |
| Vertical jump to NaN | numerics | see the NaN section |

### Overfitting, underfitting, double descent, grokking

- **Overfitting** is the crossover: training loss keeps falling while validation loss rises. Mild cases respond to dropout, weight decay or early stopping; severe cases need more data, augmentation or a smaller model.
- **Underfitting** is both curves high and flat. Check the learning rate before the architecture: a tiny LR looks exactly like low capacity, and one fix takes five seconds.
- **Double descent** (Nakkiran et al. 2019) breaks the classical U-curve: as model size grows past the interpolation threshold (where training error hits zero), test error first rises, then falls again. It also happens as a function of epochs for a fixed model. Do not stop at the first upturn.
- **Grokking** (Power et al. 2022) is the opposite surprise: training accuracy reaches 100%, validation stays at chance for thousands of steps, and then validation jumps to near-perfect. Early stopping is not always trustworthy on small algorithmic tasks.

### Loss spikes and learning rate issues

A spike is a sudden jump (0.3 to 2.5 in one step), sometimes followed by recovery. Causes: an outlier or corrupted sample, a wrong label, or an effective LR change from a scheduler restart. With gradient clipping the spike usually recovers, because the anomalous gradient can only move the weights a bounded amount. Without clipping, one spike can poison momentum and the run may never recover. This is why clipping is near-mandatory for long runs.

Log per batch, not per epoch. A single batch that spikes 100x disappears inside an epoch average but can still destabilize the optimizer.

The LR leaves two signatures: too high gives oscillation or divergence; too low gives a flat curve that looks like low capacity. If the loss is flat, lower and raise the LR by 10x before changing the model.

## The silent bugs

These are the worst class: no crash, no warning, no NaN, just a model that is 5-15% worse than it should be.

| Bug | Why it is silent | Symptom |
|---|---|---|
| Missing `model.eval()` during validation | dropout stays on and BatchNorm uses noisy batch statistics instead of running estimates | validation loss looks high and noisy; you add regularization and make it worse |
| Missing `model.train()` after validation | dropout stays off during training | overfits, and regularization appears not to work |
| Double softmax | loss is valid, gradients flow | accuracy ceiling |
| Scheduler steps per micro-batch with accumulation | schedule runs N times too fast | LR is at its minimum for most of training |
| Integer cast in the middle | no error, no gradient through the cast | a branch stops learning |
| Random augmentation on validation | metrics gain variance | validation jumps between epochs |
| Normalization stats computed on train+val | subtle leakage | optimistic metrics, especially on small data |
| Frozen pretrained layers never unfrozen | no error | fine-tuning looks useless |
| Storing the loss tensor | graph kept alive | OOM after thousands of steps |
| Shuffled inputs but not labels | no error | loss stuck at `log C` |

The `model.eval()` bug deserves emphasis because it is probably the most common. In `eval` mode dropout is the identity (inverted dropout already scaled the activations at train time), and BatchNorm uses its running estimates, which are the stable statistics you want at validation. In `train` mode, BatchNorm uses the current batch's mean and variance; with a small validation batch those are noisy, so your validation loss is both higher and noisier than reality. The cure is two lines and a habit:

```python
model.eval()
with torch.no_grad():
    ...
model.train()
```

## Weight initialization

Initialization chooses the optimizer's starting point. Bad init saturates activations or kills gradients, and the loss stays at its initial value forever. Good init keeps the signal variance roughly constant through depth.

### The variance argument

For a layer `y = Wx` with `n` inputs, independent zero-mean weights and inputs, `Var(y) = n · Var(w) · Var(x)`. If `n·Var(w) > 1` the signal grows geometrically with depth; if it is `< 1` it shrinks. After 10 layers a factor of 2 per layer is 1024x, and a factor of 0.5 is about 0.001x. The goal is `n · Var(w) ≈ 1`, with details set by the activation.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Activation variance over ten layers on a log scale. A factor of 2 per layer grows to 1024 times; a factor of 1 stays flat; a factor of 0.5 falls to about 0.001 times.">
<path class="ln" d="M60,30 V200 H404"/>
<line class="gr dash" x1="60" y1="40" x2="400" y2="40"/>
<line class="gr dash" x1="60" y1="115" x2="400" y2="115"/>
<line class="gr dash" x1="60" y1="190" x2="400" y2="190"/>
<text class="s m" x="54" y="44" text-anchor="end">1024×</text>
<text class="s m" x="54" y="119" text-anchor="end">1×</text>
<text class="s m" x="54" y="194" text-anchor="end">0.001×</text>
<path class="lw" d="M60,115 L400,40"/>
<path class="lo" d="M60,115 L400,115"/>
<path class="lw" d="M60,115 L400,190"/>
<text class="s wa" x="406" y="44">explodes</text>
<text class="s ok" x="406" y="119">stable</text>
<text class="s wa" x="406" y="194">vanishes</text>
<text class="s wa" x="240" y="88">n·Var(w) = 2</text>
<text class="s ok" x="240" y="108">n·Var(w) = 1</text>
<text class="s wa" x="150" y="140">n·Var(w) = 0.5 (Xavier + ReLU)</text>
<text class="s m" x="60" y="220" text-anchor="middle">0</text>
<text class="s m" x="230" y="220" text-anchor="middle">5</text>
<text class="s m" x="400" y="220" text-anchor="middle">10</text>
<text class="s m" x="400" y="240" text-anchor="end">layer →</text>
</svg>
<figcaption>Each layer multiplies the signal by n·Var(w). Ten layers turn a factor of 2 or 0.5 into a 1024x explosion or collapse.</figcaption>
</figure>

### Xavier, He, and why BatchNorm changes the question

- **Xavier/Glorot** (Glorot & Bengio 2010): `Var(w) = 2/(fan_in + fan_out)`. Averaging the two fan sizes keeps both the forward activations and the backward gradients stable. It assumes a roughly linear or tanh activation.
- **Kaiming/He** (He et al. 2015): `Var(w) = 2/fan_in` for ReLU. ReLU zeroes half the units, so the signal variance halves at every layer under Xavier; the factor 2 puts it back. For leaky ReLU with slope `a`, the factor becomes `2/((1 + a^2)·fan_in)`.
- **BatchNorm** (Ioffe & Szegedy 2015) normalizes each layer's activations, which makes initialization much less critical: even a badly scaled start gets rescaled. The paper explicitly notes you can be "less careful about initialization" and use higher learning rates. This is a big part of why ResNets train so easily.

### PyTorch defaults

`nn.Linear` initializes weights from `U(-√k, √k)` with `k = 1/fan_in`, and the bias the same way (per the PyTorch docs). `nn.Conv2d` uses a Kaiming-uniform variant. These are reasonable defaults. Change them only when you have a symptom, such as activations with a wildly wrong scale on the first batch or instability in the first few steps. Then print the first-batch activation statistics before changing anything.

### μP: the same hyperparameters at every width

Hyperparameters tuned on a small model often do not transfer to a big one, because the optimal learning rate and initialization scale depend on width under the standard parametrization. **Maximal Update Parametrization (μP)** changes the scaling of initialization, learning rate and multipliers with width so that the optimal hyperparameters stay roughly constant as width grows. Yang et al. (2022) demonstrated **μTransfer**: tune on a small proxy in μP, then use the same hyperparameters zero-shot on the full model. In their experiments, tuning a 13M-parameter proxy beat published BERT-large numbers, and tuning a 40M proxy beat published 6.7B GPT-3 numbers at 7% of pretraining cost. Practical takeaway: if you plan to scale width, set up μP before you tune, or your tuned LR will be wrong at the larger size.

## Understanding training instability

Instability has a signature long before it has a NaN: the gradient norm creeps up, the loss gets noisier, and weight norms grow. Monitoring those three numbers is how you see it coming.

### Gradient monitoring and clipping

Log the **global gradient norm** every step (the L2 norm of all gradients concatenated), the per-layer norms periodically, and the **parameter norms**. The ratio `‖g‖/‖p‖` is the best single early-warning number: above 1, the update is larger than the parameter itself.

**Gradient norm clipping** (Pascanu et al. 2013 introduced it for exploding RNN gradients) caps the global norm at `max_norm` while keeping the direction:

```
if ‖g‖ > max_norm:  g ← g · max_norm / ‖g‖
else:              g ← g
```

It is global, not per-parameter, precisely so that the relative sizes of gradients across layers are preserved. PyTorch's `clip_grad_norm_` computes the norm over all parameter gradients "as if the norms of the individual gradients were concatenated into a single vector" and modifies them in place; it returns the pre-clip norm, which is exactly what you want to log.

Choosing `max_norm`: log the norms for the first hundred steps without clipping, look at the distribution, and set the threshold near the 90th-95th percentile. Common values are 1.0 for transformers (the usual default in Hugging Face training loops), 0.5-5 for RNNs, and often none for BatchNorm CNNs because BatchNorm already stabilizes the scale.

Watch the **clip rate**: the fraction of steps that were clipped. A few percent is healthy. Above 50% means gradients are consistently too large: LR too high, batch too small, or an architecture that amplifies gradients. 100% means clipping is doing the optimizer's job for it.

### Restart strategies

When a run destabilizes, the useful moves, roughly in order:

1. **Roll back to the last good checkpoint.** NaN is irreversible; the weights are gone.
2. **Inspect the batch that broke it.** Print input min/max/mean, label, and the loss. Corrupted samples and absurd features are common.
3. **Skip that batch** (or fix the data) and confirm the run continues.
4. **Lower the LR** by 2-10x, or extend warmup, or clip tighter. If the loss spiked right after a scheduler change, suspect the scheduler.
5. **Switch precision strategy** if it is an fp16 overflow: bf16 if the hardware supports it, or keep more ops in fp32.
6. **Restart with a better-conditioned setup** if it keeps happening: normalization, residual connections, smaller LR, smaller batch, better init.

Save checkpoints often enough that "roll back" is cheap. That is the only real defense against a late NaN.

### Hyperparameter transfer scaling

The last piece is the one most people skip: the hyperparameters that work at one scale are not the ones that work at another. Beyond μP, the practical rules are:

- learning rate often needs to shrink as width grows (μP gives the precise scaling),
- batch size and LR interact (linear scaling with warmup is the standard starting point, Goyal et al. 2017),
- weight decay should be decoupled from the LR (AdamW, Loshchilov & Hutter 2019), because L2 regularization and true weight decay are not equivalent for adaptive optimizers,
- and every one of these should be re-tuned at the target scale or transferred with a method that was designed for it.

## Before you compare two runs: control nondeterminism

Debugging is only possible if the same bug reproduces. PyTorch's reproducibility notes list the sources: separate Python, NumPy and PyTorch RNGs; cuDNN convolution benchmarking (`torch.backends.cudnn.benchmark`); nondeterministic CUDA kernels (atomics, some SDPA backward paths); DataLoader workers with their own RNG state; and Python hash randomization. The standard ceremony:

```python
import random, numpy as np, torch
random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
# DataLoader: worker_init_fn=..., generator=torch.Generator().manual_seed(0)
```

`torch.use_deterministic_algorithms(True)` is the strict mode: it forces deterministic implementations where they exist and raises `RuntimeError` where they do not (for example `index_add_` on CUDA). It is excellent for finding the nondeterministic op in your pipeline, and it can be too strict for training.

Even then, bitwise reproducibility across machines is not guaranteed: different PyTorch versions, CUDA versions, GPU architectures, and even different physical GPUs of the same model can differ in the last bits. Report seeds and confidence intervals, and do not build conclusions on the fourth decimal.

## Recall

1. Why is the single-batch overfit test the first debugging move, and what does a pass look like?
2. What is the expected initial loss for a 10-class classifier, and what does a much lower or much higher value mean?
3. Why is a double softmax silent, and what is the fix?
4. Name four sources of nondeterminism in a PyTorch training pipeline.
5. How does `clip_grad_norm_` scale gradients, and why is it global rather than per-parameter?
6. What does `GradScaler` do when it detects an inf or NaN gradient?
7. Why can `x + 1e-8` fail as an epsilon guard in fp16?
8. What are the signatures of overfitting, underfitting and a loss spike on a curve?

<details><summary>Answers</summary>

1. Because these models can fit noise (Zhang et al. 2017), so failing to fit one batch points to a bug, not capacity. A pass is loss near zero and accuracy 1.0 after 500-1000 steps on one fixed batch with augmentation and dropout off.
2. `log 10 = 2.303`. Much lower means a class bias before training (leak or bad last-layer bias); much higher means the loss computes something unexpected, such as a double softmax.
3. `CrossEntropyLoss` already applies `log_softmax`, so a model that ends in `softmax` just gets a second squashing: the loss is valid and gradients flow, but the true-class probability is capped and accuracy plateaus. Return raw logits from the model.
4. Any four of: the separate Python, NumPy and PyTorch RNGs; cuDNN benchmark/nondeterministic convolution algorithms; CUDA atomic operations (including some SDPA backward paths); DataLoader worker RNG state; Python hash randomization.
5. If the total norm exceeds `max_norm`, every gradient is multiplied by `max_norm/‖g‖`; otherwise nothing changes. It is global so that the relative gradient sizes across layers are preserved (a per-parameter clip would distort them).
6. `scaler.step(optimizer)` skips the optimizer step so the parameters are not corrupted, and `scaler.update()` multiplies the scale by the backoff factor (0.5 by default).
7. Because fp16 has few significand bits: near 1.0 the spacing is about `1e-3`, and `1e-8` is below fp16's smallest subnormal, so it flushes to zero. The guard must be computed in fp32 or scaled to the tensor's magnitude.
8. Overfitting: train keeps falling while validation turns up. Underfitting: both curves high and flat. Spike: a sudden jump, often recovering, usually from an outlier batch or an LR event.

</details>

## Sources

**Loss landscape and generalization**

- Dauphin, Pascanu, Gulcehre, Cho, Ganguli, Bengio. *Identifying and attacking the saddle point problem in high-dimensional non-convex optimization.* NeurIPS 2014. [arXiv:1406.2572](https://arxiv.org/abs/1406.2572)
- Keskar, Mudigere, Nocedal, Smelyanskiy, Tang. *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima.* ICLR 2017. [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)
- Li, Xu, Taylor, Studer, Goldstein. *Visualizing the Loss Landscape of Neural Nets.* NeurIPS 2018. [arXiv:1712.09913](https://arxiv.org/abs/1712.09913)
- Garipov, Izmailov, Podoprikhin, Vetrov, Wilson. *Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs.* NeurIPS 2018. [arXiv:1802.10026](https://arxiv.org/abs/1802.10026)
- Foret, Kleiner, Mobahi, Neyshabur. *Sharpness-Aware Minimization for Efficiently Improving Generalization.* ICLR 2021. [arXiv:2010.01412](https://arxiv.org/abs/2010.01412)
- Nakkiran, Kaplun, Bansal, Yang, Barak, Sutskever. *Deep Double Descent: Where Bigger Models and More Data Hurt.* 2019. [arXiv:1912.02292](https://arxiv.org/abs/1912.02292)
- Power, Burda, Edwards, Babuschkin, Misra. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* 2022. [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)

**Debugging practice**

- Karpathy. *A Recipe for Training Neural Networks.* 2019. [karpathy.github.io](http://karpathy.github.io/2019/04/25/recipe/)
- Zhang, Bengio, Hardt, Recht, Vinyals. *Understanding deep learning requires rethinking generalization.* ICLR 2017. [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)
- Bengio. *Practical recommendations for gradient-based training of deep architectures.* 2012. [arXiv:1206.5533](https://arxiv.org/abs/1206.5533)
- Smith. *Cyclical Learning Rates for Training Neural Networks.* WACV 2017. [arXiv:1506.01186](https://arxiv.org/abs/1506.01186)
- Goyal, Dollár, Girshick, Noordhuis, Wesolowski, Kyrola, Tulloch, Jia, He. *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour.* 2017. [arXiv:1706.02677](https://arxiv.org/abs/1706.02677)

**Numerics and stability**

- Micikevicius et al. *Mixed Precision Training.* ICLR 2018. [arXiv:1710.03740](https://arxiv.org/abs/1710.03740)
- Pascanu, Mikolov, Bengio. *On the difficulty of training Recurrent Neural Networks.* ICML 2013. [arXiv:1211.5063](https://arxiv.org/abs/1211.5063)
- Loshchilov, Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Ba, Kiros, Hinton. *Layer Normalization.* 2016. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
- PyTorch docs: [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html), [Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html), [Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html), [`clip_grad_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html), [`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [`logsumexp`](https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html), [`use_deterministic_algorithms`](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html), [`BatchNorm2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html), [`Dropout`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html), [`Adam`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html)
- PyTorch source docstrings: [`detect_anomaly`](https://github.com/pytorch/pytorch/blob/main/torch/autograd/anomaly_mode.py), [`GradScaler`](https://github.com/pytorch/pytorch/blob/main/torch/amp/grad_scaler.py)

**Initialization and scaling**

- Glorot, Bengio. *Understanding the difficulty of training deep feedforward neural networks.* AISTATS 2010. [PMLR 9:249-256](https://proceedings.mlr.press/v9/glorot10a.html)
- He, Zhang, Ren, Sun. *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.* ICCV 2015. [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
- Ioffe, Szegedy. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
- Yang et al. *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer.* NeurIPS 2021. [arXiv:2203.03466](https://arxiv.org/abs/2203.03466)
