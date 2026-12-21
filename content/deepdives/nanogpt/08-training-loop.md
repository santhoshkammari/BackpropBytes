# 08. The training loop

> Scope: the main loop of `train.py` (nanoGPT); the main loop of `scripts/base_train.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Start: setup model, optimizer, data"] --> B["Set LR for this step"]
    B --> C{"Eval step?"}
    C -->|Yes| D["Estimate val loss, log, save checkpoint"]
    C -->|No| E["Gradient accumulation loop"]
    D --> E
    E --> F["Forward: logits, loss"]
    F --> G["Scale loss by 1 over accum steps"]
    G --> H["Prefetch next batch"]
    H --> I["Backward, adds to .grad"]
    I --> J{"More micro steps?"}
    J -->|Yes| F
    J -->|No| K["Clip gradients"]
    K --> L["Optimizer step"]
    L --> M["Zero gradients"]
    M --> N["Log time, tokens per second, MFU"]
    N --> O{"iter > max_iters?"}
    O -->|No| B
    O -->|Yes| P["Destroy process group, exit"]
```

```mermaid
sequenceDiagram
    participant L as Loop
    participant D as train_loader
    participant M as model
    participant O as optimizer
    L->>L: last_step? eval, CORE, sample, save
    L->>L: synchronize, t0
    loop grad_accum_steps
        L->>M: forward(x, y)
        M-->>L: loss
        L->>M: backward(loss / accum)
        L->>D: next batch (prefetch)
        D-->>L: x, y, state
    end
    L->>L: set lr, momentum, weight decay from schedules
    L->>O: step (reduce, update, gather)
    O-->>L: updated params
    L->>M: zero_grad
    L->>L: synchronize, t1, log EMA loss, tok/s, MFU, ETA
    L->>L: step += 1
```

## What this part does

The loop is the conductor. It calls the data loader, the model, the optimizer and the schedule in the right order, handles mixed precision and gradient accumulation, and writes the checkpoints.

- Input: the built model, the optimizer, the loaders, all the config globals.
- Output: a trained model in memory, and `ckpt.pt` files on disk.

## File map

| Path | What it is |
| - | - |
| `train.py` lines 249-336 | The nanoGPT loop. |
| `train.py` lines 214-228 | `estimate_loss`, called from the loop. |
| `scripts/base_train.py` lines 415-594 | The nanochat loop. |
| `scripts/base_train.py` lines 359-386 | The three schedules. |
| `scripts/chat_sft.py` lines 330-490 | The SFT loop, same skeleton. |

## How it works, step by step

### 1. nanoGPT: setup before the loop

- `ddp` detection and process group init (§09).
- `tokens_per_iter = grad_accum * world_size * batch_size * block_size`, printed once.
- Seeds, tf32 flags, autocast context `ctx`, `ptdtype`.
- Data loader closure, vocab size from `meta.pkl`, model, GradScaler, optimizer, `torch.compile`, DDP wrap, wandb init.
- The first batch is fetched before the loop: `X, Y = get_batch('train')`.

### 2. One iteration

```python
lr = get_lr(iter_num) if decay_lr else learning_rate
for param_group in optimizer.param_groups:
    param_group['lr'] = lr
```

Then evaluation and checkpointing, only on `master_process` and only every `eval_interval`:

```python
if iter_num % eval_interval == 0 and master_process:
    losses = estimate_loss()
    if losses['val'] < best_val_loss or always_save_checkpoint:
        best_val_loss = losses['val']
        if iter_num > 0:
            checkpoint = {'model': ..., 'optimizer': ..., 'model_args': ..., 'iter_num': ..., 'best_val_loss': ..., 'config': ...}
            torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
```

Then the update:

```python
for micro_step in range(gradient_accumulation_steps):
    if ddp:
        model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
    with ctx:
        logits, loss = model(X, Y)
        loss = loss / gradient_accumulation_steps
    X, Y = get_batch('train')      # prefetch while the GPU works
    scaler.scale(loss).backward()
if grad_clip != 0.0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)
```

Four ideas are packed into those lines:

- **Gradient accumulation**: the loss is divided by the number of micro steps, so the sum of the gradients equals the mean over the big batch. The optimizer steps once.
- **Delayed gradient sync**: `require_backward_grad_sync` is set to false for all but the last micro step. This is what `model.no_sync()` does internally, written out because the author dislikes the context manager. It avoids `N-1` all-reduces per step.
- **Prefetch**: the next batch is fetched after the forward pass but before the backward pass. The CPU loads data while the GPU runs backward.
- **Mixed precision**: `ctx` is `autocast` on CUDA, and `GradScaler` multiplies the loss before backward and unscales before the step when dtype is fp16. In bf16 the scaler is disabled (`enabled=False`) and does nothing.

Finally timing:

```python
dt = time.time() - t0
lossf = loss.item() * gradient_accumulation_steps   # undo the division
mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)  # after 5 iters
running_mfu = 0.9 * running_mfu + 0.1 * mfu
```

`loss.item()` is a CPU-GPU sync point, noted in the code. The MFU estimate is a 90/10 exponential average, so the printed number is smooth.

### 3. Stopping and cleanup

`iter_num += 1`, then `if iter_num > max_iters: break`. After the loop, `destroy_process_group()` when DDP.

### 4. nanochat: the same skeleton, more bookkeeping

`base_train.py` runs `num_iterations + 1` passes, so the last pass can evaluate and save without training. Each pass:

1. `last_step = step == num_iterations`, and `flops_so_far` is computed for logging.
2. Validation: every `--eval-every` steps (and at the end) it builds a fresh val loader, runs `evaluate_bpb` over `eval_tokens` tokens, tracks the minimum, logs.
3. CORE metric: every `--core-metric-every` steps, on the *uncompiled* model, with FP8 turned off.
4. Sampling: every `--sample-every` steps, seven fixed prompts, `Engine.generate_batch` with temperature 0.
5. Checkpoint: at the end or every `--save-every` steps, with model, optimizer shards and a metadata dict.
6. The update: `grad_accum_steps` micro steps, each `loss = model(x, y)`, `loss /= grad_accum`, `backward()`, then `next(train_loader)` to prefetch.
7. Schedules are applied to every group (`lr = initial_lr * lrm`, Muon momentum and weight decay updated).
8. Optimizer step, zero grad, and logging: EMA of loss with debias, tokens/sec, MFU, ETA.
9. After the first step, `gc.collect()`, `gc.freeze()` and `gc.disable()`, with a manual collect every 5000 steps. The comment explains that Python's GC spends about 500 ms scanning cycles it barely cleans, so it is turned off during the run.

`grad_accum_steps` is derived, not configured: `total_batch_size // (device_batch_size * max_seq_len * world_size)`.

### 5. estimate_loss: the eval pass in nanoGPT

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
```

Four details:

- `no_grad` stops the graph from being built, so the eval uses much less memory than training.
- `model.eval()` switches off dropout, and `model.train()` restores it. Forget the second and the rest of training runs without dropout.
- `eval_iters` batches are averaged. The default is 200, which is 200 x batch x block tokens; that is why eval takes a while and runs only every `eval_interval`.
- It evaluates both train and val. The train number is a sanity check: if train loss is far below val, the model is memorizing.

The loss here is the mean over positions, the same number the training step optimizes.

### 6. The logging math in nanochat

After the optimizer step:

```python
smooth = 0.9 * smooth + 0.1 * loss
debiased = smooth / (1 - 0.9 ** (step + 1))
tok_per_sec = total_batch_size / dt
mfu = 100 * num_flops_per_token * total_batch_size / dt / (gpu_peak_flops * world_size)
```

- An exponential moving average makes the printed loss readable. The debias divides by `1 - beta^t`, because the EMA starts at zero and is biased low for the first steps.
- `tok_per_sec` uses the whole global batch, not the per-rank one, so it is the same number on every rank.
- MFU multiplies by 100, so it prints as a percent. The peak comes from the table in `common.py` (§13).
- ETA ignores the first 10 steps (compile, warm-up) and divides the remaining steps by the average of the rest.

The printed line includes the dataloader position (`epoch`, `pq`, `rg`), so you can see how many times the model has seen the data.

### 7. Why the GC is turned off

After the first step:

```python
gc.collect()
gc.freeze()
gc.disable()
```

then `gc.collect()` every 5000 steps.

The comment is unusually candid: Python's garbage collector spends about 500 ms scanning for cycles quite frequently, and frees very little. `freeze()` moves every live object out of the collector's view, `disable()` stops the automatic runs, and the periodic manual collect handles anything long-lived. On a run of thousands of steps this saves real minutes.

### 8. Resume and loop state

A nanochat checkpoint stores more than weights:

| Key | Why it is there |
| - | - |
| `step` | Where the schedules are. |
| `val_bpb` | The last measured validation loss. |
| `model_config` | To rebuild the exact model shape. |
| `user_config` | To inherit flags in later scripts. |
| `device_batch_size`, `max_seq_len`, `total_batch_size` | To rebuild the same batch shape. |
| `dataloader_state_dict` | Where in the parquet stream the loader was. |
| `loop_state` | `min_val_bpb`, `smooth_train_loss`, `total_training_time`. |

The loop state is what makes the resumed run's logs continuous instead of restarting the EMA and the ETA from zero. The dataloader state is what makes the data stream continue instead of repeating (§03). Without both, a resume is a new run that happens to start from good weights.

`--resume-from-step` selects which checkpoint to load. The save condition explicitly skips saving at the resume step, so resuming does not overwrite the checkpoint it just read.

### 9. What happens at the last step

The loop runs `num_iterations + 1` times. On the last pass `last_step` is true, so:

1. validation bpb runs,
2. CORE runs,
3. samples are drawn,
4. a checkpoint is saved,
5. the loop breaks before the training step.

So the final numbers are measured on the final weights, and the final checkpoint contains them. No work is lost at the boundary.

## Key data structures

| Thing | Meaning |
| - | - |
| `X, Y` | The next micro-batch, always one batch ahead. |
| `loss` | Scalar tensor of the last micro step, divided by the accumulation count. |
| `running_mfu` (nanoGPT) | Smoothed model FLOPs utilization. |
| `smooth_train_loss`, `debias` (nanochat) | EMA of the loss and its bias correction. |
| `dataloader_state_dict` | Where the loader is, saved in the checkpoint for exact resume. |
| `meta_data` (nanochat) | `step`, `val_bpb`, `model_config`, `user_config`, `loop_state`. |

## Pseudocode

Simplified nanoGPT loop:

```python
X, Y = get_batch("train")
for it in count():
    set_lr(get_lr(it))
    if it % eval_interval == 0 and master:
        losses = estimate_loss()
        if losses["val"] < best or always_save:
            torch.save(ckpt, "out/ckpt.pt")
    for micro in range(accum):
        with autocast(dtype):
            _, loss = model(X, Y)
            loss = loss / accum
        X, Y = get_batch("train")
        scaler.scale(loss).backward()
    clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer); scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if it > max_iters: break
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `max_iters`, `lr_decay_iters` | nanoGPT | Length of the run and of the schedule. |
| `gradient_accumulation_steps` | both | Micro steps per optimizer step. Divided by world size in nanoGPT. |
| `batch_size`, `block_size` | both | Batch shape. |
| `eval_interval`, `eval_iters`, `log_interval` | nanoGPT | How often to evaluate, how many batches per eval, how often to print. |
| `always_save_checkpoint` | nanoGPT | Save every eval, not only on improvement. |
| `--eval-every`, `--eval-tokens`, `--save-every`, `--sample-every`, `--core-metric-every` | nanochat | The same controls, plus CORE and sampling. |
| `compile` / `torch.compile` | both | Graph compilation of the model. |

## How it connects

- Pulls batches from §03, runs the model from §06, steps the optimizer from §07.
- Calls evaluation (§10) and checkpointing (§09) inside the loop.
- Its precision context and compile call are explained in §13.
- The SFT and RL loops reuse this skeleton (§14).

## Not confirmed

None.
