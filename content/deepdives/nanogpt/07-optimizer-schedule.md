# 07. Optimizers and learning-rate schedules

> Scope: `GPT.configure_optimizers` in `model.py`, `get_lr` in `train.py` (nanoGPT); `MuonAdamW`, `adamw_step_fused`, `muon_step_fused` in `nanochat/optim.py`, `GPT.setup_optimizer` in `nanochat/gpt.py`, schedules in `scripts/base_train.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["All parameters"] --> B{"nanoGPT or nanochat?"}
    B -->|nanoGPT| C{"dim >= 2?"}
    C -->|Yes| D["Weight decay group"]
    C -->|No| E["No-decay group: biases, norms"]
    D --> F["AdamW, fused if CUDA"]
    E --> F
    B -->|nanochat| G{"What kind of tensor?"}
    G -->|"2D matrix in blocks"| H["Muon groups, one per shape"]
    G -->|"embedding, head, scalars"| I["AdamW groups with own LRs and betas"]
    H --> J["MuonAdamW combined optimizer"]
    I --> J
    J --> K["Step: reduce grads, update, gather"]
    F --> L["LR from schedule each step"]
    K --> L
```

```mermaid
sequenceDiagram
    participant R0 as rank 0
    participant R1 as rank 1
    participant C as NCCL
    R0->>C: reduce_scatter(my grads)
    R1->>C: reduce_scatter(my grads)
    Note over C: averaged, each rank gets its slice
    R0->>R0: update slice of AdamW or Muon chunk
    R1->>R1: update slice of AdamW or Muon chunk
    R0->>C: all_gather(updated slice)
    R1->>C: all_gather(updated slice)
    C-->>R0: full updated parameter
    C-->>R1: full updated parameter
    Note over R0,R1: gathers of early groups overlap with compute of later groups
```

## What this part does

The optimizer turns gradients into parameter updates. The schedule decides how big those updates are at each step.

- Input: `p.grad` for every parameter, filled by `loss.backward()`.
- Output: updated `p.data`, plus optimizer state (momentum, second moments) that must survive a checkpoint.

nanoGPT uses AdamW with two parameter groups. nanochat uses a hybrid: Muon for the 2D matrices inside blocks, AdamW for embeddings, the head and the scalars, with both fused into one class that also does the gradient synchronization.

## File map

| Path | What it is |
| - | - |
| `model.py` `configure_optimizers` | Splits params by dimension, builds AdamW. |
| `train.py` `get_lr` | Warmup, cosine decay, floor. |
| `nanochat/optim.py` `adamw_step_fused` | Compiled AdamW kernel. |
| `nanochat/optim.py` `muon_step_fused` | Compiled Muon kernel: momentum, orthogonalization, variance, update. |
| `nanochat/optim.py` `MuonAdamW` | `Optimizer` subclass with ZeRO-2 style sharding and async communication. |
| `nanochat/gpt.py` `setup_optimizer` | Builds the parameter groups. |
| `scripts/base_train.py` | `get_lr_multiplier`, `get_muon_momentum`, `get_weight_decay`. |
| `tests/test_optim.py` | Checks the sharded path against the single-rank path. |

## How it works, step by step

### 1. nanoGPT: two groups, then AdamW

```python
decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
optim_groups = [
    {'params': decay_params, 'weight_decay': weight_decay},
    {'params': nodecay_params, 'weight_decay': 0.0},
]
```

The rule: anything with at least 2 dimensions is a matrix or an embedding, so weight decay is fine. Biases and LayerNorm scales are 1D, so they are not decayed.

Then:

```python
fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
use_fused = fused_available and device_type == 'cuda'
optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=True)
```

The fused kernel does the whole update in one CUDA kernel instead of a chain of elementwise ops.

### 2. nanoGPT: the LR schedule

```python
def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)
```

Three phases: linear warmup from 0 to almost the max LR, cosine decay to `min_lr`, then a constant floor. The warmup divides by `warmup_iters + 1`, so the last warmup step is just below the peak, and the first decay step is exactly the peak. The comment says `lr_decay_iters` should be about `max_iters` and `min_lr` about `learning_rate/10` (Chinchilla). The loop writes the value into every `param_group['lr']` each step.

### 3. nanochat: why a different optimizer

The docstring of `optim.py` explains the design: embeddings and scalars are better served by AdamW, but the 2D matrices train faster with Muon. Muon takes the momentum-smoothed gradient and replaces it with the nearest orthogonal matrix (via an iteration), which equalizes the update scale across directions.

`GPT.setup_optimizer` builds the groups:

| Group | Params | Kind | LR (relative) | Betas | Weight decay |
| - | - | - | - | - | - |
| lm_head | unembedding | AdamW | 0.004 | (0.8, 0.96) | 0.01 |
| wte | token embedding | AdamW | 0.2 | (0.8, 0.995) | 0.001 |
| value_embeds | alternating value embeddings | AdamW | 0.1 | (0.8, 0.995) | 0.01 |
| resid_lambdas | residual scales | AdamW | 0.005 | (0.8, 0.95) | 0.05 |
| x0_lambdas | x0 blend | AdamW | 0.5 | (0.96, 0.95) | 0.0 |
| smear/backout | gate and scalars | AdamW | 0.2 | (0.8, 0.95) | 0.0 |
| block matrices | one group per tensor shape | Muon | 0.02 | beta2 0.9 | global |

Every AdamW LR is multiplied by `dmodel_lr_scale = (n_embd/768) ** -0.5`, so wider models get smaller LRs. Each group keeps `initial_lr`, and the training loop multiplies it by the schedule multiplier.

### 4. nanochat: two fused kernels

AdamW, in math form:

```text
p      *= 1 - lr * wd                     # decoupled weight decay
m       = lerp(m, g, 1 - beta1)           # first moment
v       = lerp(v, g*g, 1 - beta2)         # second moment
m_hat   = m / (1 - beta1**t)
v_hat   = v / (1 - beta2**t)
p      -= lr * m_hat / (sqrt(v_hat) + eps)
```

`adamw_step_fused` is decorated with `@torch.compile(dynamic=False, fullgraph=True)`, and all hyperparameters arrive as 0-D CPU tensors. A 0-D tensor can change value without triggering a recompile; a Python float cannot.

Muon, in the fused kernel:

1. Nesterov momentum: `buf = lerp(buf, g, 1-mu)`, `g = lerp(g, buf, mu)`.
2. Cast to bf16 when the compute dtype is bf16.
3. MuonEq row equilibration: rescale each row to the mean row norm.
4. Polar Express orthogonalization: 5 iterations of a quintic polynomial `X = a*X + X*B` (or `a*X + B*X` for wide matrices), with tabulated coefficients. This approximates the nearest orthogonal matrix.
5. Muon+ renormalization: snap the Frobenius norm to `sqrt(min(m, n))`.
6. Variance reduction (NorMuon): a factored second moment, then rescale so the update norms are even across neurons.
7. Cautious weight decay and update: `mask = (g * p) >= 0`, then `p -= lr*g + lr*wd*p*mask`. The mask means decay is only applied where it agrees with the update direction.

The Muon LR is scaled by `max(1, rows/cols) ** 0.5`, which compensates for the aspect ratio of the matrix.

### 5. nanochat: sharded optimizer instead of DDP

nanochat does not wrap the model in `DistributedDataParallel`. Instead `MuonAdamW.step()` does the gradient reduction itself, in three phases:

- Phase 1, launch: for each group, start the async reduce. Small AdamW params (< 1024 elements) use `all_reduce(AVG)`. Large AdamW params use `reduce_scatter(AVG)`, so each rank keeps 1/N of the gradient. Muon params are stacked into one tensor, zero-padded to a multiple of the world size, and `reduce_scatter`ed.
- Phase 2, compute: wait for each group's reduce, run the fused kernel on this rank's slice or chunk, and immediately launch the matching `all_gather_into_tensor`.
- Phase 3, finish: wait on all gathers and copy the gathered values back into the real parameters.

The payoff: optimizer state is sharded (ZeRO-2 style), and communication overlaps with compute because gathers of early groups run while later groups are still computing. With one rank, every communication call is skipped and the code degenerates to a plain full-tensor update.

### 6. nanochat: three schedules at once

`base_train.py` defines:

```python
get_lr_multiplier(it):    warmup 40 steps, constant, warmdown over 65% to 5% of initial
get_muon_momentum(it):    0.85 -> 0.97 over 400 steps, then 0.97 -> 0.90 during warmdown
get_weight_decay(it):     cosine from the scaled value to 0
```

Before the loop, two scalings are applied:

- Learning rate: `batch_lr_scale = sqrt(total_batch_size / B_REF)`, with `B_REF = 2**19`. Standard sqrt scaling for AdamW, applied to Muon too as an admitted assumption.
- Weight decay: `wd_scaled = wd * sqrt(B/B_REF) * (D_REF/D)`, which keeps `T_epoch = B/(lr*wd*D)` constant, from the T_epoch paper.

### 7. The AdamW kernel, line by line

`adamw_step_fused` is one compiled function with a specific order:

```python
p32 = p.float(); g32 = grad.float()
p32.mul_(1 - lr * wd)                       # decoupled decay, before the update
m.lerp_(g32, 1 - beta1)                     # m = beta1*m + (1-beta1)*g
v.lerp_(g32.square(), 1 - beta2)            # v = beta2*v + (1-beta2)*g^2
bias1, bias2 = 1 - beta1**t, 1 - beta2**t
denom = (v / bias2).sqrt() + eps
p32.add_(m / denom, alpha=-lr / bias1)
```

Three details:

- Everything is cast to fp32 first. The embedding and value embedding weights are stored in bf16, and scalar arithmetic like `1 - beta2` loses all precision in bf16. The casts fuse away.
- Weight decay comes first and multiplies the parameter. This is AdamW's decoupled decay, not L2 added to the gradient.
- The bias correction is folded into `denom` and `alpha`, which is algebraically the same as the textbook `m_hat / (sqrt(v_hat) + eps)`.

The hyperparameters are 0-D CPU tensors, filled in place before the call. `torch.compile` specializes on shapes and dtypes, not on tensor *values*, so a changing learning rate does not trigger a recompile. Passing Python floats would.

### 8. What Muon does, mathematically

Plain SGD-momentum on a matrix `W` gives an update `G` with a very uneven spectrum: a few directions dominate. Muon replaces `G` by the nearest semi-orthogonal matrix, `U V^T` from the SVD `G = U S V^T`. All singular values become 1, so every direction gets the same step size.

The polar iteration computes this without an SVD. Polar Express uses a quintic polynomial:

```text
A = X X^T   (wide)   or   X^T X   (tall)
B = b A + c A^2
X = a X + B X       (wide)   or   X = a X + X B   (tall)
```

Five iterations with the tabulated coefficients. The comment explains that the iteration does not converge fully to `UV^T`; it lands at `U S' V^T` with `S'` roughly in `(0.5, 1.5)`, and that is empirically fine.

After orthogonalization:

- Muon+ snaps the Frobenius norm to `sqrt(min(m, n))`, the norm of an exact semi-orthogonal matrix. This corrects under-convergence.
- NorMuon keeps a factored second moment (one vector per row or column) and rescales so the update norms are even across neurons. Orthogonalization makes the total norm right but the per-neuron scale uneven.

The final update is `p -= lr*g + lr*wd*p*mask`, with `mask = (g*p) >= 0`. Weight decay is applied only where it agrees with the update direction. This "cautious" decay avoids shrinking a weight that the gradient is trying to grow.

### 9. Sharding details

The three phases are visible in `step()`:

1. Launch every reduce without waiting.
2. For each group in order: wait for its reduce, compute, launch its gather.
3. Wait for all gathers, copy back.

The overlap comes from step 2: while group `k+1` computes, the gather of group `k` runs on the network.

Details worth knowing:

- Small AdamW params (< 1024 elements, the scalars and the `ve_gate`s) use `all_reduce` and are replicated on every rank. Sharding them would cost more than it saves.
- Large AdamW params `reduce_scatter` along dimension 0, so `shape[0]` must divide by the world size. The assert says so.
- Muon groups are stacked `(K, rows, cols)`, `reduce_scatter` gives each rank `ceil(K/N)` matrices, and `all_gather` returns the updated stack. If `K` does not divide by `N`, the stack is zero-padded and the padding is ignored on copy-back.
- The `stacked_grads` buffer is reused as the `all_gather` output, so both tensors are never alive at once.
- With one rank, `world_size == 1` and every branch takes the "no communication" path: the code is the same, only the branches differ. That is why `tests/test_optim.py` can compare sharded against single-rank.

One consequence: there is no DDP wrapper, so there is no separate gradient bucket or all-reduce in the backward pass. The gradients are reduced at the start of `step()`, once, in whatever layout the optimizer wants.

### 10. The schedule math

`base_train.py` has three functions:

```python
def get_lr_multiplier(it):
    if it < warmup: return (it + 1) / warmup
    if it < total - warmdown: return 1.0
    return lerp(1.0, final_frac, (it - (total - warmdown)) / warmdown)
```

- Warmup: 40 steps, linear from 0 to 1.
- Constant: most of the run.
- Warmdown: the last 65% of iterations, linear down to 5% of the initial LR.

The warmdown is long on purpose. Most of the loss drop at the end comes from annealing, and a long tail lets the model settle.

`get_muon_momentum(it)` goes 0.85 to 0.97 over 400 steps, then back to 0.90 during warmdown. High momentum early stabilizes the orthogonalized direction; lower momentum at the end lets the model respond to the shrinking LR.

`get_weight_decay(it)` is a cosine from the scaled value to 0, so regularization fades exactly when the model is converging.

Two scalings are applied before the loop:

- `batch_lr_scale = sqrt(total_batch_size / B_REF)`, `B_REF = 2**19`. The standard square-root LR scaling with batch size. The code applies it to Muon too, and the comments admit that is an assumption, not a derivation.
- `wd_scaled = wd * sqrt(B/B_REF) * (D_REF/D)`, which keeps `T_epoch = B/(lr*wd*D)` constant (the T_epoch paper). A bigger batch means stronger decay, and a longer token horizon means weaker decay, so the effective epoch length does not change. The comment admits this theory was derived for AdamW and is applied to Muon blind.

The batch size itself is automatic when `--total-batch-size=-1`:

```python
predicted = B_REF * (target_tokens / D_REF) ** 0.383   # Power Lines
total_batch_size = 2 ** round(log2(predicted))
```

The exponent 0.383 comes from the Power Lines paper: the optimal batch grows as `D^0.383`. The result is rounded to a power of two for kernel efficiency.

## Key data structures

| Thing | Meaning |
| - | - |
| `optimizer.param_groups` | List of dicts. nanochat adds `kind` (`adamw` or `muon`), `initial_lr`, and per-kind fields. |
| `optimizer.state[p]` | AdamW: `step`, `exp_avg`, `exp_avg_sq`. Muon: `momentum_buffer`, `second_momentum_buffer`. |
| `_adamw_*_t`, `_muon_*_t` | 0-D CPU tensors reused every step to avoid recompiles. |

## Pseudocode

Simplified Muon step:

```python
buf = lerp(buf, grad, 1 - momentum)
g = lerp(grad, buf, momentum)              # Nesterov
g = orthogonalize(g, steps=5)              # Polar Express
g = g * (sqrt(min(rows, cols)) / norm(g))  # norm snap
g = g * variance_scale(g)                  # NorMuon
p -= lr * g + lr * wd * p * ((g * p) >= 0)  # cautious decay
```

Simplified schedule:

```python
if it < warmup:   lrm = (it + 1) / warmup
elif it < end - warmdown: lrm = 1.0
else:             lrm = lerp(1.0, final_frac, (it - (end - warmdown)) / warmdown)
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `learning_rate`, `min_lr`, `warmup_iters`, `lr_decay_iters`, `decay_lr` | nanoGPT | Schedule. |
| `weight_decay`, `beta1`, `beta2`, `grad_clip` | nanoGPT | AdamW and clipping. |
| `--embedding-lr`, `--unembedding-lr`, `--matrix-lr`, `--scalar-lr` | nanochat | Per-group base LRs. |
| `--weight-decay` | nanochat | Base Muon decay, scaled in the loop. |
| `--warmup-steps`, `--warmdown-ratio`, `--final-lr-frac` | nanochat | Schedule shape. |
| `--init-lr-frac` | `chat_sft.py`, `chat_rl.py` | Start fine-tuning at a fraction of the base LR. |

## How it connects

- Consumes parameters from §04/§06 and gradients from the loop (§08).
- Its state is saved and restored by checkpointing (§09).
- The sharding is the distributed strategy, so it is also referenced by §09.
- The fused kernels are a speed topic (§13).

## Not confirmed

None.
