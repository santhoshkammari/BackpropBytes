# Training Techniques: Normalization, Regularization & Gradients

## Idea
Three tool families make training reliable: normalization smooths the loss landscape, regularization stops memorization, and gradient management keeps the learning signal in a healthy range.

## Picture
```mermaid
flowchart TD
  T["Reliable training"] --> N["Normalization"]
  T --> R["Regularization"]
  T --> G["Gradient management"]
  N --> N1["BatchNorm (CNNs)"]
  N --> N2["LayerNorm / RMSNorm<br/>(Transformers, LLMs)"]
  N --> N3["GroupNorm (small batch)"]
  R --> R1["Dropout, DropPath"]
  R --> R2["Weight decay (AdamW)"]
  R --> R3["Label smoothing, Mixup, CutMix"]
  G --> G1["Clip by global norm"]
  G --> G2["Gradient accumulation"]
  G --> G3["Mixed precision + loss scaling"]
```

Training techniques sit between architecture and optimizer. Model math stays same; learning reliability changes. **Normalization** smooths optimization landscape. **Regularization** blocks noise memorization. **Gradient management** keeps learning signal in healthy range. Together, difference between training in hours and no convergence.

### What We'll Cover

- Why normalization exists, why original explanation wrong
- BatchNorm power, ugly train/eval split
- LayerNorm, why every Transformer uses it
- RMSNorm, why LLaMA dropped mean
- GroupNorm for small batches
- Pre-LN vs Post-LN
- Dropout as ensemble, Bayesian inference, noise injection
- Why AdamW exists, why plain Adam + L2 breaks
- Label smoothing and link to knowledge distillation
- Mixup and CutMix
- Gradient clipping, why direction matters more than magnitude
- Gradient accumulation for poor-person's large batches
- Full gradient health stack

## Part 1 — Normalization: Smoothing the Terrain

### The Real Reason Normalization Works

Field told wrong story for years. Ioffe and Szegedy introduced **internal covariate shift** in 2015. Idea: weight updates shift layer input distributions during training. Layer 23 sees different-looking data each iteration, chases moving target instead of useful features. BatchNorm stabilizes distributions. Story sounds neat.

Real mechanism different. In 2018, Santurkar, Tsipras, Ilyas, and Madry published "How Does Batch Normalization Help Optimization?" Experiments showed networks benefit from BatchNorm even when input distributions stay fixed. They also added explicit covariate shift *after* BatchNorm; training still worked. Internal covariate shift story: incomplete at best.

BatchNorm does deeper thing: **smooths loss landscape**. Loss surface without normalization looks like sharp cliffs, narrow ridges, deep crevasses. Gradient at current point says little about next step. With normalization, terrain becomes rolling hills. Gradient turns *predictive*: if it says go left, left usually lowers loss. Prediction improves. Higher learning rates work. Convergence speeds up.

Smoothing story fits better. Without normalization, deep-layer activations hit wildly different scales. Scales create sharp curvature in loss surface. Normalization constrains scales. Smoother scales, smoother curvature. Real win.

Next: normalization flavors. Start with one that started everything.

### Batch Normalization — The Breakthrough That Changed Everything

Imagine tiny network: one hidden layer, four features. Mini-batch of 8 samples passes through layer. Each sample produces 4 activation values. Before BatchNorm, next layer gets activations at whatever scale shows up.

BatchNorm acts hard. For each of 4 features, it looks *across all 8 samples in batch*, computes mean and variance, normalizes to zero mean and unit variance. Then subtle part: learnable scale γ and shift β. Those parameters let network undo normalization if needed. Normalization gives clean optimization starting point; γ and β keep expressiveness.

```python
def batch_norm(x, gamma, beta, eps=1e-5):
    # x: (batch_size, features) — say, (8, 4)
    mu = x.mean(dim=0)           # mean per feature across batch → (4,)
    var = x.var(dim=0)           # variance per feature across batch → (4,)
    x_hat = (x - mu) / (var + eps).sqrt()   # normalize
    return gamma * x_hat + beta             # scale and shift
```

`eps=1e-5` prevents division by zero when feature variance hits zero. Tiny constant. Remove it, some constant feature in one batch gives NaN loss.

Why γ and β? Without them, every layer output gets forced into exact same distribution: zero mean, unit variance. Clean-looking, bad idea. Some layers *need* non-zero means or larger variance. With γ and β, network can learn γ = σ\_original and β = μ\_original, recovering pre-normalization distribution. Representational power stays. Optimization start improves.

BatchNorm gets ugly here. During training, mean and variance come from current mini-batch. During inference, often one sample arrives, so no batch statistics to compute. During training, BatchNorm keeps **running exponential moving averages** of seen means and variances. Inference uses stored statistics.

```python
bn = nn.BatchNorm1d(256)

model.train()   # uses live batch statistics, updates running averages
model.eval()    # uses stored running_mean and running_var
```

Train/eval split causes many production bugs. Forget `model.eval()` before inference? Output becomes *batch-dependent*. Same input plus different companion samples gives different predictions. Teams debug this for days.

#### BN + Small Batch = Trouble

BatchNorm statistics only as good as batch. Batch size 2 gives mean from two numbers. Terrible estimator. Training gets noisy, erratic. If GPU memory forces small batches, common in detection, segmentation, 3D, skip BatchNorm. Use GroupNorm or LayerNorm. Alternative: `nn.SyncBatchNorm` aggregates statistics across GPUs for larger effective batch.

For convolutional networks, BN normalizes across (B, H, W) for each channel — all spatial positions in all samples share one mean and variance per channel. PyTorch calls this `nn.BatchNorm2d`. Reason: spatial locations inside one channel represent same feature at different positions, so joint normalization makes sense.

BatchNorm changed field. Before 2015, training deeper than ~20 layers meant careful initialization, tiny learning rates, frustration. After BatchNorm, people trained 50-, 100-, 152-layer ResNets routinely. Cost remains: batch dependency, train/eval split, stored running statistics. Those limits pushed search for alternatives.

### Layer Normalization — The Transformer's Best Friend

Layer Normalization, introduced by Ba, Kiros, and Hinton in 2016, flips normalization axis. Instead of statistics across batch for each feature, it computes statistics **across all features for each sample independently**. Each sample gets private mean and variance.

```python
def layer_norm(x, gamma, beta, eps=1e-5):
    # x: (batch_size, features) — say, (8, 4)
    mu = x.mean(dim=-1, keepdim=True)   # mean per sample → (8, 1)
    var = x.var(dim=-1, keepdim=True)   # var per sample → (8, 1)
    x_hat = (x - mu) / (var + eps).sqrt()
    return gamma * x_hat + beta
```

Code difference looks small — `dim=0` vs `dim=-1`. Consequences huge. No batch dependency means batch size 1 works, training and inference behave identically, no running statistics, no train/eval footgun, variable-length sequences fit naturally.

LayerNorm is **normalization for Transformers**. GPT, LLaMA, BERT, T5, Mistral — all use it or RMSNorm. Reason: practical. Transformers handle variable-length sequences and often infer with batch size 1. Attention cares about feature relationships *within* one sequence, not comparisons across different sequences in batch.

Original Transformer paper (Vaswani et al., 2017) put LayerNorm *after* residual addition: `LayerNorm(x + Sublayer(x))`. This is **Post-LN**. Later work tried putting it *before* sublayer: `x + Sublayer(LayerNorm(x))`. This is **Pre-LN**.

Difference sounds cosmetic. Not cosmetic. With Post-LN, backward gradient passes through normalization on residual path. Distortion accumulates with depth. With Pre-LN, residual connection stays clean; gradient can flow end to end without normalization warp. Xiong et al. (2020) showed it formally: Pre-LN keeps gradient magnitude bounded with depth. Post-LN gradients can shrink or explode.

```python
class PreLNBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        # Normalize BEFORE the sublayer. Residual wraps AROUND the sublayer.
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]  # ln1(x) is cheap; PyTorch caches it
        x = x + self.ffn(self.ln2(x))
        return x
```

Most modern LLMs — GPT-2, GPT-3, LLaMA, Mistral — use Pre-LN. Post-LN can sometimes reach slightly better final performance, but it needs careful warmup and stays brittle early. Pre-LN trains stably out of box. Expensive training run wants stability.

### RMSNorm — When the Mean Doesn't Matter

In 2019, Zhang and Sennrich asked hard question: does LayerNorm mean subtraction help? Experiments said, for Transformer-class models, *not really*. Variance normalization does most work. Mean subtraction mostly extra weight.

**RMSNorm** (Root Mean Square Normalization) follows that result. It drops mean subtraction and divides by root mean square of activations. No mean, no shift parameter β — only scale parameter γ.

```python
def rms_norm(x, gamma, eps=1e-6):
    # x: (batch_size, features)
    rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()
    return (x / rms) * gamma
```

Fewer operations, fewer parameters, same performance. LLaMA paper said it plain: "We replace LayerNorm with RMSNorm for efficiency. We did not observe any degradation in performance." At 65B parameters and trillions of tokens, saving two operations per normalization layer becomes real wall-clock savings — roughly 7-10% faster.

RMSNorm now default for modern LLMs: LLaMA 1/2/3, Mistral, Gemma. Building new Transformer from scratch in 2024? Reach for RMSNorm. LayerNorm still works fine; no rush to swap existing codebase. Trend clear.

### Group Normalization — For When Your Batch Is Tiny

Wu and He (2018) at Facebook AI introduced Group Normalization to solve BatchNorm batch-size problem. Idea: split channels into groups, normalize within each group, per sample. Example: 256 channels with 32 groups gives 32 groups of 8 channels, each with own mean and variance.

```python
gn = nn.GroupNorm(num_groups=32, num_channels=256)

# Edge cases that connect everything:
# num_groups == num_channels → Instance Normalization
# num_groups == 1           → Layer Normalization
```

GroupNorm has no batch dependency. Performance stays near BatchNorm on vision tasks without large batches. Detectron2 defaults to GroupNorm for this reason. Object detection often runs batch size 2 per GPU because large images and feature pyramids eat memory. BatchNorm fails there. GroupNorm works.

**Instance Normalization** is extreme case: one channel per group. Each channel of each sample gets normalized independently, stripping per-instance style information like mean brightness and contrast. Good for style transfer. Rarely useful elsewhere.

### Choosing Your Normalization

| **Method** | **Normalizes Across** | **Best For** | **Batch Dependency** | **Train/Eval Difference** |
|---|---|---|---|---|
| **BatchNorm** | Batch + spatial, per channel | CNNs with batch ≥ 32 | Yes | Yes — running stats |
| **LayerNorm** | All features, per sample | Transformers, RNNs | No | No |
| **RMSNorm** | All features (RMS only), per sample | Modern LLMs (LLaMA, Mistral) | No | No |
| **GroupNorm** | Channel groups, per sample | Detection, segmentation (small batch) | No | No |
| **InstanceNorm** | Single channel, per sample | Style transfer | No | No |

Placement note. Transformers default to Pre-LN because gradients stay stable. CNN convention is `Conv → BN → ReLU`. Across architectures, **normalize before dropout, never after**. Normalizing after dropout measures dropped-out activations and skews statistics.

Want more? Next: why dropout approximates Bayesian inference, why Adam + L2 breaks, why label smoothing connects to knowledge distillation.

## Part 2 — Regularization: Keeping the Model Honest

Model that memorizes training data perfectly is useless. Model must generalize to unseen data. Regularization blocks memorization by constraining capacity or injecting noise, forcing robust patterns instead of surface quirks.

Think of regularization as friction. No friction: powerful model slides into deepest, sharpest groove in training loss, often fitting noise in one dataset. Regularization adds friction, keeps model on smoother paths that generalize.

### Dropout — Three Ways to Think About It

During training, dropout randomly sets fraction *p* of neuron activations to zero. Each forward pass uses new random mask, so different subset of network stays active. During inference, all neurons stay active, with outputs scaled to compensate.

```python
class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, drop_rate=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Dropout(drop_rate),      # applied AFTER activation
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)
```

Code looks straightforward. Interesting part: why it works. Three useful views. Each shows different angle.

**Ensemble interpretation.** Each dropout mask creates different "sub-network" — different subset of neurons and connections. Network with 1,000 neurons and p=0.5 has 2^1000 possible sub-networks. Training with dropout approximates training all of them with shared weights. Inference with all neurons and scaled weights approximates averaging predictions from that huge ensemble. Ensemble effect boosts accuracy.

**Bayesian interpretation.** Gal and Ghahramani (2016) showed dropout acts like approximate variational inference. Bayesian view wants *distribution* over weights, not one best setting, so uncertainty stays explicit. Dropout approximately samples from that distribution. Practical result: **Monte Carlo Dropout**. Keep dropout on at test time, run same input many times, inspect prediction spread. Wide spread means uncertain model. Narrow spread means confident model. Cheap uncertainty estimates.

**Noise injection interpretation.** Randomly dropping neurons adds noise to forward pass, so network cannot rely too heavily on one neuron. Information spreads across redundant pathways. If neuron 47 always fires for "cat," dropout forces cat signal to spread across many neurons. Distributed representations generalize better.

Implementation detail trips people up: **inverted dropout**. Modern frameworks scale surviving activations by 1/(1-p) during training, not inference. Expected values stay consistent. Older code may scale at inference instead; math is same. Inverted dropout keeps inference path clean.

Typical rates: **0.1** for Transformer attention and FFN layers, **0.2–0.5** for fully-connected layers in older architectures. Disable dropout during inference. Forget `model.eval()`, predictions change every run. Fine for MC Dropout. Disaster otherwise.

#### Dropout Is Fading from Large Models

Large pre-trained models increasingly use **zero dropout**. When dataset is huge, billions of tokens, overfitting stops being bottleneck and optimization speed becomes bottleneck. Dropout noise slows convergence. Modern large-scale training leans on weight decay and data augmentation instead. Dropout not obsolete; moderate models and datasets still benefit a lot. Do not cargo-cult it into every architecture.

Standard dropout kills individual neurons. **DropPath** (also called stochastic depth, Huang et al. 2016) kills whole residual blocks. During training, each block can be bypassed, so input skips through identity connection as if block vanished. Drop probability often rises with depth: shallow blocks rarely skipped, deep blocks skipped more.

Reason this works: deep residual networks contain many blocks that learn small refinements, not always needed. Random skipping forces each block to matter on its own and stops deep blocks from depending on exact output of previous block. DropPath is standard in Vision Transformers (ViT, Swin, DeiT) and modern ResNets. Residual architecture often wants DropPath more than standard dropout.

### Weight Decay — The Most Important Regularizer You'll Ever Use

Idea looks simple: each update step, shrink weights a little toward zero. Math adds penalty term to loss: `L_total = L_original + (λ/2) · ||w||²`. Penalty gradient is `λ·w`, pulling weights toward zero. Smaller weights usually mean smoother decision boundaries and better generalization.

With classic SGD, penalty-on-loss and per-step shrinkage are mathematically identical. Update becomes `w ← w - lr · (∂L/∂w + λ·w)`, which rearranges to `w ← (1 - lr·λ) · w - lr · ∂L/∂w`. Factor `(1 - lr·λ)` is decay: each step multiplies weights by slightly less than 1.

With Adam, equivalence breaks. Break matters. Field tolerated bug for years.

In standard Adam, traditional L2 regularization adds penalty term `λ·w` to gradient. Penalized gradient then flows through Adam's first and second moments. Problem: Adam scales each parameter inversely to historical gradient size. Parameters with large historical gradients get smaller updates. Same scaling now hits regularization term. Large-gradient parameters get *less* regularization; small-gradient parameters get *more*. Backward from desired behavior.

Loshchilov and Hutter (2019) identified issue and proposed **AdamW** — decoupled weight decay. Fix is simple: apply Adam step to gradient alone, then apply weight decay as separate direct shrinkage on weights. Decay never enters moment estimates. Adaptive scaling never distorts it.

```python
# Adam + L2 (subtly broken)
# gradient += weight_decay * param       ← penalty enters moment estimates
# param -= lr * adam_step(gradient)      ← distorted regularization

# AdamW (correct)
# param -= lr * adam_step(gradient)      ← clean Adam step
# param -= lr * weight_decay * param     ← direct, undistorted shrinkage

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01    # typical range: 0.01 to 0.1
)
```

Weight decay is most universal regularizer. Nearly every modern training recipe uses it — ResNets, Transformers, LLMs, vision models, everything. Typical values: 0.01 for Transformers, up to 0.1 for CNNs. Common convention: skip weight decay on bias terms and normalization parameters (γ, β). Those parameters play different roles; pushing them toward zero can hurt.

### Label Smoothing — Teaching the Model to Say "I'm Not Sure"

Standard classification targets are hard: `[0, 0, 1, 0]` for class 3 of 4. Model is told to put 100% probability on correct class and 0% on rest. That drives logits toward infinity and makes model *infinitely confident*. Problem: overconfident model becomes badly **calibrated**. If model says 95% confident, it should be right about 95% of time, but overconfident models often miss that.

**Label smoothing** softens targets. With ε = 0.1 and 4 classes, hard target `[0, 0, 1, 0]` becomes `[0.025, 0.025, 0.925, 0.025]`. Model no longer needs infinite logits. Goal becomes 92.5% on correct class, with remaining probability mass spread across others.

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

PyTorch does it in one line. Cost is negligible. Effects are real: better calibration, better generalization, neat link to knowledge distillation. Müller, Kornblith, and Hinton (2019) showed label smoothing acts like distillation from uniform-distribution "teacher." Model learns to hedge, keeping internal representations less clustered and more informative.

Catch exists. Müller et al. also found label smoothing can *hurt* knowledge distillation when teacher was also trained with smoothing. Smoothed teacher's penultimate-layer representations cluster tightly, making them worse soft targets. Deep learning full of interactions like this.

Standard ε = 0.1. Common in competitive image classification and machine translation. Cost stays tiny, benefit stays consistent. Hard to justify skipping it for classification.

### Mixup and CutMix — Blending Reality

Mixup (Zhang et al., 2018) blends two random training samples — inputs and labels both. If sample A is cat with [1, 0] and sample B is dog with [0, 1], Mixup with λ = 0.3 creates 70% cat pixels + 30% dog pixels, with label [0.7, 0.3]. Mixing coefficient λ comes from Beta(α, α), usually α ≈ 0.2.

Sounds weird. Reason: Mixup pushes model to behave *linearly between training examples*. Instead of sharp, brittle decision boundaries that perfectly separate training data, model learns smooth transitions. Smooth transitions generalize better to test points between seen examples.

**CutMix** (Yun et al., 2019) does similar thing spatially: cut rectangular patch from one image, paste onto another, mix labels by patch area. More natural for vision. Model sees real image regions instead of ghostly alpha blends. It also forces predictions to use different object parts, not one discriminative patch.

Both techniques are standard in competitive vision pipelines. Regularizer, calibration helper, data augmentation. Three jobs, one move.

### Early Stopping — The Simplest Regularizer

Monitor validation loss. When improvement stops, stop training. Reason: early epochs learn real patterns; late epochs memorize noise. Best generalization usually sits in middle.

```python
best_val_loss = float('inf')
patience, wait = 10, 0

for epoch in range(max_epochs):
    train_one_epoch(model, train_loader, optimizer)
    val_loss = evaluate(model, val_loader)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        wait = 0
        torch.save(model.state_dict(), 'best.pt')
    else:
        wait += 1
        if wait >= patience:
            break

model.load_state_dict(torch.load('best.pt'))
```

**Patience** — allowed epochs with no improvement — is only hyperparameter. Too low: stop on temporary plateau. Too high: waste compute memorizing noise. Typical range: 5-20 epochs. Always save checkpoint at best validation loss, not final epoch. Final epoch usually worse.

### How Regularizers Work Together

Regularizers stack; they do not replace each other. Typical modern recipe: **AdamW** with weight\_decay=0.01, **label smoothing** at 0.1 for classification, **dropout** at 0.1 for medium models, **data augmentation** for vision, **early stopping** as safety net. Each attacks overfitting from different side — weight decay constrains magnitude, dropout forces redundancy, label smoothing reduces overconfidence, augmentation expands effective dataset.

## Part 3 — Gradient Management: Keeping the Signal Alive

Perfect normalization and many regularizers still do not guarantee stable training. One bad batch can spike gradients, throw weights into bad region, waste days. Opposite failure also happens: gradients shrink toward zero across many layers, model stops learning while loss barely moves. Gradient management prevents both disasters.

### Gradient Clipping — The Safety Net

Gradient clipping caps gradient size before weight update. Two approaches exist. Difference matters.

**Clip by value** clamps each gradient element independently: above *v* becomes *v*, below -*v* becomes -*v*. Simple, but direction changes. In 2D, northeast gradient can become more eastward if only north component gets clipped. Optimizer then follows direction loss landscape did not suggest. Optimization can suffer.

**Clip by global norm** computes total gradient norm across all parameters. If norm exceeds threshold, all gradients scale down proportionally — same direction, smaller magnitude. Relative relationships across layers stay intact. This is preferred approach.

```python
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

Order matters: `backward()` → `clip` → `step()`. Clip after `step()` does nothing. Weights already changed. Seatbelt after crash.

#### Gradient Clipping Is Non-Negotiable for Sequence Models

RNNs and Transformers with long sequences create very deep computational graphs — effectively one "layer" per time step. Backprop through these graphs is numerically volatile. Without clipping, one outlier batch can spike gradients enough to ruin full training run. `max_norm` = 1.0 is common default. Some LLM recipes use 0.5 for extra safety.

### Gradient Accumulation — Large Batches on Small GPUs

Many training recipes want batch sizes of 256, 1024, or millions of tokens. GPU might fit only 32 samples. Gradient accumulation bridges gap: run N forward/backward passes on small micro-batches, let gradients accumulate in `.grad` buffers, then do one optimizer step. Effective batch size becomes N × micro\_batch\_size.

```python
accum_steps = 8   # effective batch = 8 × 32 = 256
optimizer.zero_grad()

for i, (x, y) in enumerate(train_loader):
    loss = criterion(model(x), y)
    loss = loss / accum_steps       # normalize so gradients average correctly
    loss.backward()                 # gradients accumulate in .grad buffers

    if (i + 1) % accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
```

`loss / accum_steps` is easy to forget and essential. Without it, accumulated gradient becomes N times larger than true large-batch gradient, so effective learning rate also becomes N times larger. Runs diverge for this exact reason.

GPT-3 used effective batch size of 3.2 million tokens. No single GPU fits that. Training accumulated across hundreds of micro-batches on hundreds of GPUs. Gradient accumulation is not hack. It is standard large-scale training mechanism.

### Mixed Precision and Loss Scaling

Modern GPUs run much faster in half precision (16-bit) than full precision (32-bit). Mixed precision keeps master weights in FP32 but runs forward and backward passes in FP16 or BF16. Speedup is often 2x or more. Memory use drops roughly by half.

FP16 has limited dynamic range. Small gradients can underflow to zero and kill learning signal. **Loss scaling** fixes this: multiply loss by large factor, say 1024, before `backward()`, pushing gradients out of underflow zone. Unscale before optimizer step. PyTorch `GradScaler` does this automatically with dynamic scaling, raising scale when stable and lowering it on overflow (inf/NaN).

```python
scaler = torch.cuda.amp.GradScaler()

for x, y in train_loader:
    with torch.cuda.amp.autocast():          # forward pass in FP16
        loss = criterion(model(x), y)

    scaler.scale(loss).backward()             # scaled backward pass
    scaler.unscale_(optimizer)                # unscale before clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)                    # step with unscaled gradients
    scaler.update()                           # adjust scale factor
    optimizer.zero_grad()
```

**BF16** (bfloat16) keeps FP32 exponent range, so gradient underflow is much less likely and loss scaling is usually unnecessary. Hardware with BF16 support — A100, H100, TPUs — should prefer it over FP16. Mantissa precision is lower, but stability gain usually wins.

### The Full Gradient Health Stack

No single technique solves gradient problems. Modern deep networks combine all of them. Interactions matter for debugging.

**Proper initialization** (He for ReLU, Xavier for tanh/sigmoid) sets initial weight magnitudes so gradients neither explode nor vanish at training start. One-time setup. Big effect.

**Normalization** (BatchNorm, LayerNorm, RMSNorm) keeps activations in healthy range on each forward pass. Bounded activations make bounded gradients more likely.

**Residual connections** create gradient highway. Without skip connections in 100-layer network, gradient must survive 100 multiplicative transforms, each able to amplify or shrink it. With skip connections, gradient can flow from loss to early layers almost directly. Reason ResNets and Transformers work at such depth.

**Activation functions** matter too. Sigmoid and tanh saturate, so large inputs give near-zero gradients. ReLU fixed vanishing on one side but introduced dying neurons. GELU and SiLU give smooth, non-saturating alternatives. Standard in Transformers.

**Gradient clipping** is final safety net. Even with everything else, outlier batches or numerical edge cases can create spikes. Clipping stops damage.

Modern setup often uses all five: He initialization + RMSNorm + residual connections + GELU + gradient clipping at 1.0. Combination enables networks with hundreds of layers and billions of parameters. Remove one piece, instabilities grow. Engineering stack. Effective, not elegant.

## Recall
1. According to Santurkar et al. (2018), what does BatchNorm really do?
2. What is the difference in normalization axis between BatchNorm and LayerNorm?
3. Why do modern LLMs use Pre-LN instead of Post-LN?
4. Why is clipping by global norm preferred over clipping by value?
5. In gradient accumulation, why must you divide the loss by `accum_steps`?

<details><summary>Answers</summary>

1. It smooths the loss landscape, so the gradient becomes predictive, higher learning rates work, and convergence is faster. Internal covariate shift is an incomplete story.
2. BatchNorm computes statistics per feature across the batch; LayerNorm computes statistics across all features for each sample independently, so it has no batch dependency.
3. With Pre-LN the residual path stays clean, so gradients flow end to end and stay bounded with depth. Post-LN needs careful warmup and is brittle early.
4. Global-norm clipping scales all gradients by the same factor, so the direction stays the same. Clipping by value changes each element separately and changes the direction.
5. Without it, the accumulated gradient is N times larger than the true large-batch gradient, so the effective learning rate is also N times larger and runs can diverge.

</details>

## Related on BackpropBytes
- [109 — Broadcasting in practice: pairwise distances, batch norm](../topics/109-broadcasting-in-practice-pairwise-distances-batch-norm.html)
- [126 — FP32 → FP16 mixed precision (2017) — loss scaling needed for FP16's narrow range](../topics/126-fp16-mixed-precision-loss-scaling.html)
- [127 — BF16 (2018–) — FP32 range with 8-bit exponent, no loss scaling; the common baseline](../topics/127-bf16-fp32-range-8-bit-exponent-no-loss-scaling.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
