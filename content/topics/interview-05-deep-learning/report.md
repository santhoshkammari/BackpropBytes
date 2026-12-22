# Part 05 Interview Bank: Deep Learning

**Part:** 05 Deep Learning

**What this is:** 54 original questions on the material in Part 05, grouped by its nine sections. Each question is tagged concept, math, code or system design, has a short model answer, and ends with a link to the exact topic (or long read) that explains it. Try answering out loud before opening the answer.

The questions are deliberately about reasoning, not trivia. A good interview answer states the idea, gives the shape or formula, and names the trade-off.

## 1. From Neuron to Multilayer Perceptron

Long reads for this section: [Neural Network Basics](../notes/neural-network-basics.html) · [Nice to know: Deep Learning Foundations](../notes/deep-learning-foundations-nice-to-know-deep-learning-foundations.html)

```mermaid
flowchart LR
  X["x: (B, D_in)"] --> Z1["z1 = x W1^T + b1"]
  Z1 --> A1["a1 = ReLU(z1)"]
  A1 --> Z2["z2 = a1 W2^T + b2"]
  Z2 --> P["p = softmax(z2)"]
  P --> L["L = cross-entropy(p, y)"]
```

**Q1 · concept.** What does one artificial neuron compute, and why is the nonlinearity not optional?

**Model answer.** A neuron computes a weighted sum plus a bias, then applies a pointwise nonlinearity: `z = w·x + b`, `a = φ(z)`. Without `φ`, composing layers collapses to a single affine map, because a composition of affine functions is affine. The nonlinearity is what lets depth represent curved decision boundaries instead of just one hyperplane.

**Where it lives:** [t171 · The Artificial Neuron](../parts/05-deep-learning.html#t171)

**Q2 · concept.** Why can a single perceptron not solve XOR?

**Model answer.** XOR is not linearly separable: no single line separates `(0,0)` and `(1,1)` from `(0,1)` and `(1,0)`. A hidden layer can compute two different half-planes and the output layer can combine them, which is the smallest concrete argument for why depth matters.

**Where it lives:** [t173 · The XOR Wall](../parts/05-deep-learning.html#t173)

**Q3 · concept.** What does the universal approximation theorem actually promise, and what does it not promise?

**Model answer.** It says a feedforward network with a nonlinear hidden layer and enough width can approximate any continuous function on a compact set to arbitrary accuracy. It does not say the network is deep-efficient, that gradient descent will find the weights, that the approximation generalizes, or that the required width is practical.

**Where it lives:** [t175 · The Universal Approximation Theorem](../parts/05-deep-learning.html#t175)

**Q4 · concept.** Why can a deep network beat a wide shallow one at a similar parameter count?

**Model answer.** Composition builds features hierarchically: early layers make local features, later layers combine them into higher-level ones. Some functions that a deep network represents with polynomially many units require exponentially many units in a shallow network, so depth can be exponentially more parameter-efficient in theory. The catch is that deeper models are harder to optimize, which is why initialization, normalization and residual paths matter.

**Where it lives:** [t174 · Stacking Layers — The Multilayer Perceptron](../parts/05-deep-learning.html#t174)

**Q5 · concept.** What goes wrong when you stack many plain layers?

**Model answer.** Signal and gradient magnitudes shrink or explode multiplicatively, the optimization problem becomes ill-conditioned, and training loss can get worse as depth increases (the degradation problem, distinct from overfitting). Typical fixes are ReLU/GELU, He initialization, normalization, residual connections, a smaller learning rate and gradient clipping.

**Where it lives:** [t176 · Deep MLP training challenges](../parts/05-deep-learning.html#t176)

**Q6 · math.** An MLP takes 784 inputs, has one hidden layer of 256 units, and outputs 10 classes. How many trainable parameters does it have with biases?

**Model answer.** First layer: `784 × 256 + 256 = 200,960`. Output layer: `256 × 10 + 10 = 2,570`. Total: `203,530`. Without biases it would be `200,704 + 2,560 = 203,264`; the difference is exactly `256 + 10`.

**Where it lives:** [t174 · Stacking Layers — The Multilayer Perceptron](../parts/05-deep-learning.html#t174)

## 2. Loss Functions — What You Optimize

Long read for this section: [Loss Functions](../notes/loss-functions.html)

```mermaid
flowchart LR
  Z["logits z"] --> C{"stability"}
  C --> M["subtract max z"]
  M --> E["exp and normalize"]
  E --> P["probabilities p"]
  P --> CE["-log p_y"]
  CE --> G["dL/dz = p - onehot(y)"]
```

**Q7 · concept.** Compare MSE, MAE and Huber loss.

**Model answer.** MSE is `mean((y - ŷ)^2)`: smooth, but it punishes large errors quadratically and is sensitive to outliers. MAE is `mean(|y - ŷ|)`: robust in the tails, but it has a kink at zero and a constant gradient. Huber uses the quadratic form inside a threshold `δ` and the linear form outside, so it is smooth near zero and robust far away.

**Where it lives:** [t178 · Regression losses](../parts/05-deep-learning.html#t178)

**Q8 · concept.** Why use cross-entropy instead of MSE for classification?

**Model answer.** Cross-entropy `-Σ y log p` is the negative log-likelihood of the correct label, so it is the right probabilistic loss for categorical or Bernoulli outputs. With softmax or sigmoid it gives the clean gradient `p - y`, which stays large when the model is confidently wrong. MSE with a saturated sigmoid or softmax carries an extra derivative factor and can learn very slowly.

**Where it lives:** [t179 · Classification & probabilistic losses](../parts/05-deep-learning.html#t179)

**Q9 · math.** Derive the gradient of softmax cross-entropy for one example.

**Model answer.** With `p_i = exp(z_i) / Σ_j exp(z_j)` and `L = -log p_y`, differentiating gives `∂L/∂z_i = p_i - 1[i = y]`. In vector form, `∂L/∂z = p - onehot(y)`. That is why frameworks return logits from the model and fuse softmax into the loss.

**Where it lives:** [t179 · Classification & probabilistic losses](../parts/05-deep-learning.html#t179)

**Q10 · math/code.** Why subtract the maximum before softmax, and what does log-sum-exp have to do with it?

**Model answer.** Softmax is shift-invariant: `softmax(z) = softmax(z - c)`. Choosing `c = max(z)` makes every exponent non-positive, so `exp` cannot overflow. The same trick stabilizes `logsumexp(z) = max(z) + log Σ exp(z - max(z))`; `log_softmax(z)_y = z_y - logsumexp(z)`. In PyTorch, pass logits to `F.cross_entropy`, which does this internally.

**Where it lives:** [t179 · Classification & probabilistic losses](../parts/05-deep-learning.html#t179)

**Q11 · math.** What is KL divergence, and why is minimizing cross-entropy the same as minimizing KL?

**Model answer.** `KL(p || q) = Σ p log(p/q) = H(p, q) - H(p)`. The entropy `H(p)` of the target does not depend on the model `q`, so minimizing cross-entropy `H(p, q)` minimizes KL. KL is asymmetric and is not a distance; it is zero only when `p = q` almost everywhere.

**Where it lives:** [t179 · Classification & probabilistic losses](../parts/05-deep-learning.html#t179)

**Q12 · concept.** When would you reach for focal loss or a contrastive/triplet loss?

**Model answer.** Focal loss is for class imbalance where easy examples dominate: `FL = -α_t (1 - p_t)^γ log p_t`. The factor `(1 - p_t)^γ` down-weights confident examples; `γ = 0` recovers cross-entropy. Contrastive and triplet losses are for representation learning: pull positive pairs together and push negatives apart, with a temperature or margin. Use them when the goal is a useful embedding, not just a class label.

**Where it lives:** [t180 · Representation losses](../parts/05-deep-learning.html#t180)

## 3. Activations & Initialization

Long read for this section: [Training Stability](../notes/training-stability.html)

**Q13 · concept.** Why does a network without nonlinear activations collapse?

**Model answer.** Each layer is `a_l = W_l a_{l-1} + b_l`. Composing them gives another affine function, `a_L = (W_L ... W_1) a_0 + b'`, so a hundred layers have the same representational power as one. The nonlinearity must be pointwise between linear layers to break that collapse.

**Where it lives:** [t182 · Why Nonlinearity Is Everything](../parts/05-deep-learning.html#t182)

**Q14 · concept.** Compare sigmoid, tanh and ReLU.

**Model answer.** Sigmoid maps to `(0, 1)`, saturates at both ends and is not zero-centered. Tanh maps to `(-1, 1)`, is zero-centered, but still saturates. ReLU is `max(0, z)`: cheap, sparse, and does not saturate on the positive side, but it can produce dead units. The saturation matters because the derivative goes to zero there, which multiplies into the gradient of every earlier layer.

**Where it lives:** [t183 · Activation lineage](../parts/05-deep-learning.html#t183)

**Q15 · concept.** What is the dying ReLU problem, and how do you fix it?

**Model answer.** If a ReLU unit's preactivation is negative for every input, its output and gradient are always zero, so it never recovers. Common causes are a large negative bias, too high a learning rate, or bad initialization. Fixes include LeakyReLU/GELU, He initialization, a lower learning rate, normalization, and monitoring the fraction of dead units.

**Where it lives:** [t183 · Activation lineage](../parts/05-deep-learning.html#t183)

**Q16 · concept.** Why do transformers use GELU and SwiGLU?

**Model answer.** GELU is `x · Φ(x)`, a smooth probabilistic gate that often optimizes better than ReLU. SwiGLU uses `Swish(xW1) ⊙ (xW3)` followed by `W2`: a multiplicative gate that gives the feed-forward block more expressive interactions. SwiGLU adds a third projection, so implementations often reduce the hidden width to keep the parameter count comparable.

**Where it lives:** [t183 · Activation lineage](../parts/05-deep-learning.html#t183)

**Q17 · math.** Derive the difference between Xavier and He initialization.

**Model answer.** For zero-mean weights and activations, `Var(z_l) = fan_in · Var(W) · Var(a_{l-1})`. Xavier chooses `Var(W) = 2 / (fan_in + fan_out)` to preserve variance in both the forward and backward passes for roughly linear, symmetric activations. ReLU zeroes about half of its inputs, halving the variance, so He uses `Var(W) = 2 / fan_in` to compensate.

**Where it lives:** [t184 · Weight initialization](../parts/05-deep-learning.html#t184)

**Q18 · concept.** Why not initialize all weights to zero? What about biases?

**Model answer.** With zero weights, every hidden unit computes the same thing and receives the same gradient, so symmetry never breaks and the network cannot learn distinct features. Random small weights break that symmetry. Biases can safely start at zero; an output bias set to the log class priors can make the initial loss more sensible.

**Where it lives:** [t184 · Weight initialization](../parts/05-deep-learning.html#t184)

## 4. Backpropagation, Gradient Flow & Normalization

Long read for this section: [Backpropagation](../notes/backpropagation.html)

**Q19 · math.** Write the backward pass for a two-layer MLP with ReLU hidden units and softmax cross-entropy.

**Model answer.** Forward: `z1 = x W1^T + b1`, `a1 = ReLU(z1)`, `z2 = a1 W2^T + b2`, `p = softmax(z2)`, `L = CE(p, y)`. Backward: `δ2 = p - y`, `∂L/∂W2 = δ2^T a1`, `∂L/∂b2 = δ2`, `δ1 = (δ2 W2) ⊙ 1[z1 > 0]`, `∂L/∂W1 = δ1^T x`, `∂L/∂b1 = δ1`. The exact transpose depends on whether you store weights as `(out, in)` or `(in, out)`.

**Where it lives:** [t185 · Backpropagation & autograd](../parts/05-deep-learning.html#t185)

**Q20 · concept.** Why is backpropagation cheap compared with numerical differentiation?

**Model answer.** Reverse-mode autodiff computes all parameter gradients with roughly one forward and one backward pass, reusing intermediate vector-Jacobian products along the graph. Numerical finite differences need one forward pass per parameter, which is `O(P)` passes for `P` parameters. That is the difference between a training step and a sweep of the whole model for every weight.

**Where it lives:** [t185 · Backpropagation & autograd](../parts/05-deep-learning.html#t185)

**Q21 · concept.** Why do sigmoid networks suffer from vanishing gradients, and what fixes it?

**Model answer.** The sigmoid derivative is at most `1/4`, so a product over `L` layers decays roughly like `(1/4)^L`. Use ReLU/GELU, He initialization, normalization, residual connections, or shorter effective paths between layers. Gradient clipping addresses the opposite failure, exploding gradients.

**Where it lives:** [t186 · Vanishing & exploding gradients](../parts/05-deep-learning.html#t186)

**Q22 · concept.** BatchNorm, LayerNorm and RMSNorm: what axes do they normalize, and when do you use each?

**Model answer.** For `(N, C, H, W)`, BatchNorm reduces over `(N, H, W)` per channel, uses batch statistics in training and running statistics at evaluation. LayerNorm reduces over the last `D` dimensions per example; on `(B, T, D)` that is per token, and it behaves the same in train and eval. RMSNorm also reduces over the last dimensions but divides by the root mean square without subtracting the mean; it is cheaper and common in LLMs. BatchNorm suits CNNs with decent batches; LayerNorm/RMSNorm suit transformers and variable-length sequences.

**Where it lives:** [t187 · Normalization lineage](../parts/05-deep-learning.html#t187)

**Q23 · concept.** Does BatchNorm help because it reduces "internal covariate shift"?

**Model answer.** That was the original explanation, but it is incomplete and has been challenged. BatchNorm also conditions the optimization problem, allows larger learning rates and adds noise; Santurkar et al. (2018) argued the main benefit is a smoother loss landscape rather than covariate shift alone. It also behaves differently with small batches and at inference, so it is not a free win.

**Where it lives:** [t187 · Normalization lineage](../parts/05-deep-learning.html#t187)

**Q24 · math.** What do residual connections do to gradients?

**Model answer.** For `y = x + F(x)`, the Jacobian is `I + ∂F/∂x`. The identity term gives gradients a direct path to earlier layers, so they do not have to pass through every layer's Jacobian. That mitigates vanishing gradients and the degradation problem, and makes it easy for a block to learn a near-identity function.

**Where it lives:** [t186 · Vanishing & exploding gradients](../parts/05-deep-learning.html#t186)

## 5. PyTorch & the Training Loop

Long reads for this section: [PyTorch Training](../notes/pytorch-training.html) · [Frameworks: TensorFlow, Keras & JAX](../notes/frameworks-tensorflow-keras-jax.html)

```mermaid
flowchart LR
  B["batch"] --> F["forward"]
  F --> L["loss"]
  L --> BW["backward"]
  BW --> S["optimizer.step()"]
  S --> Z["zero_grad()"]
  Z --> B
```

**Q25 · concept.** What is `requires_grad`, and what does `loss.backward()` actually fill?

**Model answer.** `requires_grad=True` tells PyTorch to record operations on a tensor in the autograd graph. Calling `backward()` on a scalar computes gradients of that loss with respect to graph leaves and accumulates them into each leaf's `.grad`; it does not replace existing values. Intermediate tensors are freed unless you explicitly retain them.

**Where it lives:** [t189 · Autograd in PyTorch](../parts/05-deep-learning.html#t189)

**Q26 · concept.** Why is `optimizer.zero_grad()` needed on every step?

**Model answer.** PyTorch accumulates gradients across `backward()` calls by design, which is exactly what you want for gradient accumulation. Without zeroing, each optimizer step uses the sum of all previous gradients. `zero_grad(set_to_none=True)` is slightly faster and clearer than writing zeros into every tensor.

**Where it lives:** [t192 · The training loop](../parts/05-deep-learning.html#t192)

**Q27 · concept.** What is the difference between `model.eval()` and `torch.no_grad()`?

**Model answer.** `eval()` changes module behavior: dropout turns off, BatchNorm uses running statistics. `no_grad()` disables graph recording to save memory and time. They are independent. For inference you usually want both, but `eval()` alone still builds a graph, and `no_grad()` alone leaves dropout active.

**Where it lives:** [t190 · nn.Module](../parts/05-deep-learning.html#t190)

**Q28 · concept.** What does `nn.Module` give you?

**Model answer.** It registers parameters and buffers, composes submodules, provides `state_dict`/`load_state_dict`, `train`/`eval` modes, hooks, device movement with `.to()`, and the `forward` API. Parameters are trained; buffers (for example BatchNorm running statistics) are saved in the state dict but are not updated by the optimizer.

**Where it lives:** [t190 · nn.Module](../parts/05-deep-learning.html#t190)

**Q29 · code.** Write the correct AMP training step with `GradScaler`.

```python
optimizer.zero_grad(set_to_none=True)
with torch.autocast("cuda", dtype=torch.float16):
    loss = criterion(model(x), y)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**Model answer.** Scaling the loss multiplies every gradient by the same factor, keeping small FP16 gradients out of the underflow range. `scaler.step` unscales before the update, skips the step if any gradient is inf/nan, and `update` adjusts the scale for the next iteration. BF16 usually needs no scaler because of its wider exponent range.

**Where it lives:** [t193 · Performance & memory](../parts/05-deep-learning.html#t193)

**Q30 · system design.** When do `DataLoader` workers help, and what are the traps?

**Model answer.** Workers help when loading, decoding or augmenting data is CPU-heavy and the GPU is waiting. Traps: too many workers contend for CPU and memory, worker startup costs dominate small epochs, datasets or transforms may not be picklable, worker RNGs differ from the main process, and a worker exception can look like a hang. `pin_memory=True` speeds host-to-GPU copies; `persistent_workers=True` avoids respawning.

**Where it lives:** [t191 · Data pipeline](../parts/05-deep-learning.html#t191)

**Q31 · code.** Why do `cross_entropy` shapes bite people?

**Model answer.** `F.cross_entropy` expects raw logits of shape `(N, C)` and class-index targets `(N,)`; for higher-rank inputs the class dimension is at index 1, so logits are `(N, C, d1, ...)` and targets are `(N, d1, ...)`. `BCEWithLogitsLoss` expects matching float tensors and applies sigmoid internally. Passing softmax probabilities to `cross_entropy` applies log-softmax twice; passing one-hot targets where indices are expected is an error. Keep logits as logits until the loss.

**Where it lives:** [t192 · The training loop](../parts/05-deep-learning.html#t192)

## 6. Optimization — Optimizers & Learning-Rate Schedules

Long read for this section: [Optimization Algorithms & Schedules](../notes/optimization-algorithms-schedules.html)

**Q32 · math.** Compare SGD, momentum and Adam, and give their updates.

**Model answer.** SGD: `θ ← θ - η g`. Momentum keeps `v ← βv + g` and updates `θ ← θ - ηv`, smoothing noisy directions and accelerating consistent ones. Adam keeps `m ← β1 m + (1-β1)g` and `v ← β2 v + (1-β2)g²`, bias-corrects them, and updates `θ ← θ - η m̂/(√v̂ + ε)`, giving each parameter its own effective step size.

**Where it lives:** [t198 · Optimizer lineage](../parts/05-deep-learning.html#t198)

**Q33 · math.** Why does Adam need bias correction?

**Model answer.** The moments start at zero, so early estimates are biased toward zero: at step `t`, `E[m_t] ≈ (1 - β1^t) E[g]`, and similarly for `v`. Dividing by `1 - β^t` removes that factor. With `β1 = 0.9`, the first-step estimate is ten times too small without correction.

**Where it lives:** [t197 · Moving averages](../parts/05-deep-learning.html#t197)

**Q34 · concept.** What is the difference between Adam and AdamW?

**Model answer.** Adam with L2 adds `λθ` to the gradient, and that term then goes through the adaptive `1/√v` scaling, so the effective decay varies by parameter. AdamW applies weight decay directly to the weights, outside the adaptive update: `θ ← θ - ηλθ`. That decouples decay from the learning rate and usually generalizes better.

**Where it lives:** [t198 · Optimizer lineage](../parts/05-deep-learning.html#t198)

**Q35 · concept.** Why warm up the learning rate?

**Model answer.** Early in training, Adam's second-moment estimate is based on very few samples and can be unstable, and a large step at a random initialization can be destructive. Warmup ramps the rate from small to the target over some steps, then a schedule such as cosine decay reduces it. It is especially standard for transformers and large batches.

**Where it lives:** [t199 · Learning-rate schedules](../parts/05-deep-learning.html#t199)

**Q36 · system design.** You double the batch size. What do you do to the learning rate?

**Model answer.** A common starting point is linear scaling, doubling the learning rate with warmup, because the gradient estimate is less noisy. Square-root scaling is an alternative when you also adjust epochs or regularization. Treat either as a heuristic: retune, watch for instability, and remember that Adam's per-parameter scaling changes the picture. Larger batches often need more warmup and may benefit from LARS/LAMB.

**Where it lives:** [t199 · Learning-rate schedules](../parts/05-deep-learning.html#t199)

## 7. Making Training Work

Long reads for this section: [Training Techniques](../notes/training-techniques-normalization-regularization-gradients.html) · [Training Debugging & Stability](../notes/training-debugging-stability.html)

**Q37 · concept.** Are L2 regularization and weight decay the same thing?

**Model answer.** For plain SGD they coincide: adding `λ||θ||²/2` to the loss produces the gradient term `λθ`, equivalent to decay when the learning rate is accounted for. For adaptive optimizers they do not: the L2 gradient is divided by `√v`, so decay is uneven. That is precisely the bug AdamW fixes.

**Where it lives:** [t200 · Regularization](../parts/05-deep-learning.html#t200)

**Q38 · concept.** How does dropout work at training and test time?

**Model answer.** During training, sample a mask `m ~ Bernoulli(1 - p)`, then use `(m ⊙ a) / (1 - p)` (inverted dropout). At test time, use the identity, with no scaling. It regularizes by preventing units from co-adapting and can be read as an ensemble of subnetworks. It is not automatically good in every architecture, and it interacts with BatchNorm.

**Where it lives:** [t200 · Regularization](../parts/05-deep-learning.html#t200)

**Q39 · concept.** Train loss falls but validation loss rises. What do you check and do?

**Model answer.** First check for leakage or duplicate rows across splits, and make sure evaluation is in `eval()` mode. If the gap is real, it is overfitting: add data or augmentation, increase weight decay/dropout, use early stopping, or reduce capacity. If train loss is also high, the problem is underfitting, not overfitting.

**Where it lives:** [t201 · Generalization phenomena](../parts/05-deep-learning.html#t201)

**Q40 · concept.** A model's loss will not move. How do you debug it?

**Model answer.** Check data, labels and shapes first. Then try to overfit one tiny batch: if you cannot, it is a wiring or optimization bug, not a generalization issue. Inspect loss values, logits, gradient norms, dead units, the learning rate and `requires_grad`. Add a known-good baseline and a deterministic seed before changing the architecture.

**Where it lives:** [t202 · Debugging & stability](../parts/05-deep-learning.html#t202)

**Q41 · concept.** How do you make a PyTorch run reproducible?

**Model answer.** Seed Python, NumPy and Torch; set `torch.use_deterministic_algorithms(True)` where supported; seed DataLoader workers with a generator; avoid nondeterministic kernels; pin library versions and hardware; and save the config. Perfect determinism can cost throughput, so document what you traded away.

**Where it lives:** [t204 · Reproducibility](../parts/05-deep-learning.html#t204)

**Q42 · system design.** How do you tune hyperparameters without wasting compute?

**Model answer.** Search learning rate and weight decay on a log scale, prefer random search or Bayesian optimization over a grid, and use early-stopping schedulers such as ASHA or successive halving to kill weak trials. Fix the validation protocol first, tune on a budget, then retrain on the full data with the chosen recipe.

**Where it lives:** [t205 · Hyperparameter tuning](../parts/05-deep-learning.html#t205)

## 8. Training at Scale

Long read for this section: [Scaling & Efficiency](../notes/scaling-efficiency.html)

```mermaid
flowchart TB
  W["weights"] --> M["model states"]
  G["gradients"] --> M
  O["optimizer states m, v"] --> M
  A["saved activations"] --> P["peak GPU memory"]
  M --> P
  T["temporaries and fragmentation"] --> P
```

**Q43 · system design.** Where does GPU memory go during training?

**Model answer.** Weights, gradients, optimizer states, saved activations, and temporaries/fragmentation. With mixed-precision Adam, model states are often about 16 bytes per parameter: 2-byte weight, 2-byte gradient, 4-byte FP32 master weight, and 4 bytes each for `m` and `v`. Activations can dominate for long sequences or large batches, which is why checkpointing and sharding matter.

**Where it lives:** [t206 · GPU & memory fundamentals](../parts/05-deep-learning.html#t206)

**Q44 · system design.** Explain ZeRO stages 1, 2 and 3.

**Model answer.** ZeRO shards model states across data-parallel ranks: stage 1 shards optimizer states, stage 2 also shards gradients, stage 3 also shards parameters. Each rank stores and updates about `1/N` of the sharded state. Stages 1–2 keep communication close to plain data parallelism; stage 3 adds parameter all-gathers, for roughly a 1.5× communication volume. PyTorch's FSDP is the same idea.

**Where it lives:** [t209 · Parallelism lineage](../parts/05-deep-learning.html#t209)

**Q45 · system design.** Compare data, tensor and pipeline parallelism.

**Model answer.** Data parallelism replicates the model and splits the batch; DDP uses one process per GPU and all-reduces gradients. Tensor parallelism splits individual matmuls across devices and needs fast interconnect. Pipeline parallelism splits layers into stages and runs microbatches to fill the pipeline, with a bubble at the ends. Large training runs combine them into 3D or 4D parallelism.

**Where it lives:** [t209 · Parallelism lineage](../parts/05-deep-learning.html#t209)

**Q46 · concept.** FP16, BF16 and FP8: what actually changes?

**Model answer.** FP16 has 5 exponent and 10 mantissa bits: good precision, narrow range, so it needs loss scaling. BF16 has 8 exponent and 7 mantissa bits: FP32-like range with less precision, usually no scaling. FP8 (E4M3 or E5M2) trades even more precision/range and needs per-tensor or block scaling, with master weights and accumulations kept in higher precision.

**Where it lives:** [t207 · Precision lineage](../parts/05-deep-learning.html#t207)

**Q47 · code.** Why loss scaling for FP16, and what does `GradScaler` do?

**Model answer.** Small gradients underflow to zero in FP16. Multiply the loss by `S` before backward, so every gradient is multiplied by `S` by the chain rule; unscale before the optimizer step. A dynamic scaler increases `S` after a run without inf/nan and halves it (skipping the step) when overflow appears. BF16 usually does not need this because its exponent range is much wider.

**Where it lives:** [t207 · Precision lineage](../parts/05-deep-learning.html#t207)

**Q48 · system design.** What is gradient accumulation, and what is the BatchNorm trap?

**Model answer.** Run `K` microbatches, backward each, and step the optimizer once, giving an effective batch of `K × micro_batch`. If each microbatch loss is a mean, divide by `K` (or weight correctly) so the accumulated gradient matches a single large batch. BatchNorm statistics are computed per microbatch, so accumulation is not identical to one large batch; use synchronization or adjust the norm.

**Where it lives:** [t208 · Batch size & gradient accumulation](../parts/05-deep-learning.html#t208)

**Q49 · math.** Explain scaling laws in one minute.

**Model answer.** Loss falls roughly as a power law in parameters, data and compute, and for dense transformers compute is about `C ≈ 6ND`. Chinchilla-style compute-optimal allocation scales parameters and tokens together, near 20 tokens per parameter, but inference cost shifts the practical optimum toward smaller models trained longer. Scaling laws guide budgets; they do not guarantee a given architecture or data mix will follow them.

**Where it lives:** [t211 · Scaling laws](../parts/05-deep-learning.html#t211)

## 9. Training Lifecycle & Reuse

Long read for this section: [Nice to know: Training Deep Networks](../notes/training-deep-networks-nice-to-know-training-deep-networks.html)

**Q50 · system design.** What goes into a checkpoint?

**Model answer.** Model `state_dict`, optimizer state, scheduler state, AMP scaler, global step/epoch, RNG states, data sampler position, config and metrics. For exact resumption, all of it matters, not just the weights. Save atomically (temporary file then rename) and keep enough metadata to know what produced it.

**Where it lives:** [t214 · Checkpointing infrastructure](../parts/05-deep-learning.html#t214)

**Q51 · concept.** Transfer learning: when do you freeze the backbone, and when do you fine-tune?

**Model answer.** Freeze and train a head when the target dataset is small and close to the source domain: it is cheap and resists overfitting. Fine-tune, with a smaller learning rate, when you have more data or a domain shift; discriminative learning rates or gradual unfreezing help. Always compare with a frozen baseline before assuming fine-tuning is better.

**Where it lives:** [t216 · Transfer learning](../parts/05-deep-learning.html#t216)

**Q52 · concept.** What is catastrophic forgetting, and how do you fight it?

**Model answer.** Training on a new task overwrites weights that were important for earlier tasks, so old performance collapses. Options: replay old data, train multi-task, regularize important weights (EWC), use adapters/LoRA, distill from the old model, or merge checkpoints. Measure old-task accuracy after every stage; otherwise the forgetting is invisible.

**Where it lives:** [t217 · Continual learning](../parts/05-deep-learning.html#t217)

**Q53 · concept.** Explain LoRA and QLoRA.

**Model answer.** LoRA freezes `W` and learns `ΔW = (α/r) B A` with rank `r ≪ min(d, k)`. `A` is random and `B` is zero, so the model starts unchanged; only `A` and `B` receive gradients. QLoRA stores the frozen base in 4-bit NF4 with double quantization, adds LoRA adapters, and uses paged optimizers for memory spikes. Compute still happens in higher precision; the memory saving is mostly the frozen base.

**Where it lives:** [t218 · PEFT lineage](../parts/05-deep-learning.html#t218)

**Q54 · concept.** What is knowledge distillation?

**Model answer.** Train a student to match a teacher's soft outputs, often with a temperature `T`: `L = α CE(y, p_s) + (1-α) T² KL(p_t^T || p_s^T)`, optionally plus feature or relation losses. Soft targets carry similarity information that one-hot labels do not, and the student can be smaller, faster, or cheaper to serve.

**Where it lives:** [t219 · Knowledge distillation](../parts/05-deep-learning.html#t219)
