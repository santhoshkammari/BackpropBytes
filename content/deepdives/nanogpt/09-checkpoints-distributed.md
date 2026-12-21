# 09. Checkpoints and distributed state

> Scope: checkpoint save/resume in `train.py` and `sample.py` (nanoGPT); `nanochat/checkpoint_manager.py`, `compute_init` in `nanochat/common.py`, and the optimizer sharding in `nanochat/optim.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Training process"] --> B["Save a checkpoint"]
    B --> C{"nanoGPT"}
    C --> D["One file ckpt.pt with model, optimizer, model_args, iter, best val, config"]
    B --> E{"nanochat"}
    E --> F["Rank 0: model_000123.pt and meta_000123.json"]
    E --> G["Every rank: optim_000123_rankN.pt"]
    D --> H["Resume: load, strip _orig_mod prefix, rebuild model, load optimizer"]
    F --> I["Resume: read meta, build model on meta device, to_empty, init, load assign"]
    G --> I
    I --> J["Restore loop state and dataloader position"]
```

```mermaid
sequenceDiagram
    participant R0 as rank 0
    participant R1 as rank 1
    participant S as Disk
    R0->>S: model_000123.pt
    R0->>S: meta_000123.json
    R1->>S: optim_000123_rank1.pt
    R0->>S: optim_000123_rank0.pt
    Note over S: resume later, maybe on other nodes
    R0->>S: read meta_000123.json
    R0->>S: read model_000123.pt
    R1->>S: read model_000123.pt
    R0->>S: read optim_000123_rank0.pt
    R1->>S: read optim_000123_rank1.pt
    R0->>R0: rebuild on meta device, to_empty, init, load
    R1->>R1: rebuild on meta device, to_empty, init, load
```

## What this part does

Training can stop at any time: a crash, a preemption, a scheduled pause. A checkpoint must hold everything needed to continue exactly, and in a distributed run it must also account for state that lives on different ranks.

- Input: model parameters, optimizer state, loop counters, config, data-loader position.
- Output: files on disk that a later process can turn back into the same run.

## File map

| Path | What it is |
| - | - |
| `train.py` lines 158-202 | Resume branch and optimizer restore. |
| `train.py` lines 274-286 | Saving. |
| `sample.py` lines 35-46 | Loading a model for sampling. |
| `nanochat/checkpoint_manager.py` | Save, load, build, find tag, find step. |
| `nanochat/common.py` `compute_init` | Process group setup. |
| `nanochat/optim.py` `MuonAdamW` | Sharded optimizer state. |
| `tests/test_engine.py`, `tests/test_optim.py` | Exercise the compiled and sharded paths. |

## How it works, step by step

### 1. nanoGPT: one dictionary, one file

```python
checkpoint = {
    'model': raw_model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'model_args': model_args,
    'iter_num': iter_num,
    'best_val_loss': best_val_loss,
    'config': config,
}
torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
```

`raw_model` is `model.module` under DDP, so the keys do not carry the `module.` prefix. But when the model was compiled and not wrapped, `raw_model` is still the compiled module, and its state dict keys start with `_orig_mod.` (the wrapper `torch.compile` adds). The resume code handles this with a prefix strip:

```python
unwanted_prefix = '_orig_mod.'
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
```

The comment says the author is not sure why the prefix sometimes appears, which is an honest note about a real footgun.

On resume, some model fields are forced from the checkpoint rather than the command line:

```python
for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
    model_args[k] = checkpoint_model_args[k]
```

Otherwise the state dict would not fit. Fields like `dropout` stay as the user asked. After building and loading, `iter_num` and `best_val_loss` are restored, the optimizer loads its state, and `checkpoint = None` frees the memory.

Resume is chosen by `init_from = 'resume'`. The `out_dir` must already contain `ckpt.pt`.

### 2. nanoGPT: what DDP owns

With `torchrun`, each process:

- calls `init_process_group(backend)` (`nccl` by default),
- reads `RANK`, `LOCAL_RANK`, `WORLD_SIZE`,
- binds to `cuda:<LOCAL_RANK>` and calls `torch.cuda.set_device`,
- treats rank 0 as `master_process` for logging and saving,
- divides `gradient_accumulation_steps` by the world size, so the global batch stays the same,
- seeds differently per rank (`1337 + ddp_rank`).

DDP replicates the parameters on every GPU and all-reduces gradients in the backward pass. The README's todo list mentions FSDP as future work, so it is not implemented here.

### 3. nanochat: model, metadata, optimizer shards

`save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank)`:

- Rank 0 writes `model_{step:06d}.pt` and `meta_{step:06d}.json`.
- *Every* rank writes `optim_{step:06d}_rank{rank}.pt`.

The reason is in the code comment: the optimizer state is sharded across ranks (§07), so no single rank has the whole thing. Replicated saving would waste space and be wrong for the sharded slices.

The metadata JSON holds `step`, `val_bpb`, `model_config`, `user_config`, `device_batch_size`, `max_seq_len`, `total_batch_size`, `dataloader_state_dict`, and `loop_state` (`min_val_bpb`, `smooth_train_loss`, `total_training_time`). That is everything needed to resume the run, not just the weights.

### 4. nanochat: rebuild the model

`build_model` is a careful sequence:

1. Load the model state dict and the metadata.
2. On CPU or MPS, cast bf16 tensors to float. Those devices do not run bf16 well.
3. Remove the `_orig_mod.` prefix from every key.
4. Patch old checkpoints: if `window_pattern` is missing, set `"L"`; if `resid_lambdas` or `x0_lambdas` are missing, create ones or zeros.
5. Build `GPTConfig` from the metadata and instantiate `GPT` *inside* `torch.device("meta")`. On the meta device only shapes and dtypes exist, so no memory is allocated.
6. `model.to_empty(device=device)` gives the tensors real storage with garbage values.
7. `model.init_weights()` runs, which the comment calls "dumb" but necessary: the rotary buffers are not saved in the checkpoint, so they must be computed. Then `load_state_dict(..., strict=True, assign=True)` overwrites everything with the saved values.
8. Set eval or train mode, load the tokenizer, and assert that tokenizer vocab size equals model vocab size.

`assign=True` is what makes this work with `to_empty`: it swaps the parameter objects rather than copying into them, so the meta-device placeholders are replaced.

### 5. nanochat: finding what to load

- `find_largest_model(dir)`: try tags like `d24`, take the largest depth; if none match, take the most recently modified directory.
- `find_last_step(dir)`: the largest number in `model_<step>.pt`.
- `load_model(source, ...)`: maps `"base"`, `"sft"`, `"rl"` to `base_checkpoints`, `chatsft_checkpoints`, `chatrl_checkpoints` under `NANOCHAT_BASE_DIR`.

Fine-tuning warm-starts the optimizer's momentum buffers with `load_optimizer_state`, then restores the fresh SFT learning rates, because `load_state_dict` would otherwise bring back the near-zero LRs from the end of pretraining.

### 6. nanochat: distributed setup without a DDP wrapper

`compute_init` initializes NCCL when `torchrun` env vars are present. But there is no `DistributedDataParallel` around the model. The gradient reduction happens inside `MuonAdamW.step()` (§07), and the checkpoint code knows that optimizer state is per rank. Everything else (dataloader sharding, evaluation all-reduce, print0) uses `get_dist_info()` directly.

### 7. What is actually in each file

| File | Written by | Contents |
| - | - | - |
| `model_<step>.pt` | rank 0 | The full model state dict. |
| `meta_<step>.json` | rank 0 | Plain JSON metadata, readable with `cat`. |
| `optim_<step>_rank<N>.pt` | rank N | That rank's optimizer state, including its shard of the moments. |

The metadata is JSON on purpose: it is small, human-readable, and does not need torch to inspect. The model and optimizer are `torch.save` pickles of tensor dicts.

Every rank loads the model file, so the model is read `world_size` times from the same path. On a shared filesystem the page cache makes that cheap. The optimizer file is different per rank, so there is no duplication there.

### 8. The meta-device rebuild, and why each step is needed

`build_model` is short but every line has a reason:

```python
with torch.device("meta"):
    model = GPT(model_config)       # shapes only, no memory
model.to_empty(device=device)       # real storage, garbage values
model.init_weights()               # rotary buffers, real init
model.load_state_dict(data, strict=True, assign=True)
```

- The meta device lets `GPT.__init__` run without allocating gigabytes. The class docstring warns that `__init__` runs in this context, which is why it only computes shapes and stores "fake" init values.
- `to_empty` is `to` for meta tensors: it allocates storage but does not copy anything, because there is nothing to copy.
- `init_weights` looks wasteful after `to_empty`, and the comment calls it "dumb". But the rotary `cos`/`sin` buffers are non-persistent, so they are not in the checkpoint, and `init_weights` is what computes them.
- `assign=True` makes `load_state_dict` replace the parameter objects instead of copying into them. With meta-device placeholders that is the only thing that works.

The CPU/MPS cast of bf16 to float32 is needed because those devices do not run bf16 well. On CUDA it is skipped.

### 9. Finding the checkpoint to load

Three small functions do the discovery:

- `find_largest_model(dir)` looks at subdirectory names, matches `d<number>`, and takes the largest depth. If none match, it takes the most recently modified directory. This is how "just load the best model" works without a flag.
- `find_last_step(dir)` takes the largest number in `model_<step>.pt`.
- `load_model(source, ...)` maps `base`, `sft`, `rl` to `base_checkpoints`, `chatsft_checkpoints`, `chatrl_checkpoints`, then calls `load_model_from_dir`.

So `load_model("sft")` means "the largest SFT model, at its last step". `--model-tag` and `--model-step` override each guess.

### 10. World size is part of the checkpoint

The model file is world-size independent. The optimizer files are not: each rank saves the state for the slice of parameters it owned, and the slice size depends on `world_size` (§07). These functions load exactly one shard per rank and never check the count.

Practical consequence: resume with the same number of ranks. Resuming with a different world size would ask the optimizer to load slices of the wrong shape. The code has no guard for that (not confirmed by a run, but it follows from the sharding).

nanoGPT has no such issue: its optimizer state is replicated on every rank and saved once from rank 0.

### 11. When a checkpoint is written

The two repos have opposite policies.

nanoGPT overwrites one file, and only when it is worth it:

```python
if losses['val'] < best_val_loss or always_save_checkpoint:
    best_val_loss = losses['val']
    if iter_num > 0:
        torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
```

- One file, always the best so far. Old checkpoints do not exist, so disk use is constant.
- `iter_num > 0` skips the evaluation-only warm-up step.
- `always_save_checkpoint` turns the gate off, for debugging.
- The downside: you cannot go back to step 50 000, and a run that gets worse after its best step has no later checkpoint to inspect.

nanochat keeps history:

```python
if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
    save_checkpoint(...)
```

- A file per saved step, so you can pick any of them later with `--model-step`.
- Step 0 and the resume step are skipped. Skipping the resume step means resuming never overwrites the checkpoint it just read.
- `--save-every -1` disables periodic saves, keeping only the final one.
- The downside: disk grows with the run, and nothing in `save_checkpoint` deletes old files.

### 12. What is not in the checkpoint

Both formats save weights, optimizer state, step and data position. Neither saves the random number generators: the torch CPU/GPU RNG, and Python's `random`. So a resumed run is not bit-exact. The data order and the weights continue correctly, but dropout masks, shuffling inside workers and sampling will differ from an uninterrupted run.

That is usually acceptable, because the loss is a smooth function of these small differences. It is not acceptable if you are debugging a specific divergence, where you need the same random stream.

nanochat saves two more things that nanoGPT does not: the data-loader position and the logging state (`smooth_train_loss`, `min_val_bpb`, `total_training_time`). That is what makes a resumed run's logs continuous (§08).

### 13. Operational notes

- **No atomic write.** `torch.save(model_path)` writes the final file directly. A crash during the save can leave a truncated file under the real name. The safe pattern is write to a temporary name, then rename, and the code does not do it.
- **Read amplification.** Every rank loads the whole model file. With 8 ranks that is 8 reads of the same path; the page cache usually absorbs it, but a cold start on a network filesystem pays for it.
- **Disk growth.** Each nanochat save is one model file plus one optimizer file per rank. The optimizer state (fp32 master weights plus moments) is comparable to or larger than the model, so a run with many saves fills disks quickly. Pruning is left to the operator.
- **Compile prefix.** `base_train.py` saves `orig_model.state_dict()`, the uncompiled model, so no `_orig_mod.` prefix should appear. The loader strips it anyway, with a comment calling it a hack for a torch compile issue. Harmless, and it protects against a future save path that does use the compiled model.

## Key data structures

| Thing | Fields / meaning |
| - | - |
| nanoGPT checkpoint | `model`, `optimizer`, `model_args`, `iter_num`, `best_val_loss`, `config`. |
| nanochat `meta_*.json` | `step`, `val_bpb`, `model_config`, `user_config`, `device_batch_size`, `max_seq_len`, `total_batch_size`, `dataloader_state_dict`, `loop_state`. |
| nanochat optimizer file | Per-rank pickled optimizer state dict, including sharded moments. |
| `model_config` | The `GPTConfig` fields as a dict. |

## Pseudocode

Simplified resume:

```python
ckpt = torch.load("out/ckpt.pt", map_location=device)
model_args.update({k: ckpt["model_args"][k] for k in FORCED})
model = GPT(GPTConfig(**model_args))
sd = strip_prefix(ckpt["model"], "_orig_mod.")
model.load_state_dict(sd)
optimizer.load_state_dict(ckpt["optimizer"])
iter_num, best_val_loss = ckpt["iter_num"], ckpt["best_val_loss"]
```

Simplified nanochat rebuild:

```python
model_data, _, meta = load_checkpoint(dir, step, device)
with torch.device("meta"):
    model = GPT(GPTConfig(**meta["model_config"]))
model.to_empty(device=device)
model.init_weights()
model.load_state_dict(model_data, strict=True, assign=True)
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `init_from` | nanoGPT | `resume` reads `out_dir/ckpt.pt`; `gpt2*` loads HF weights. |
| `out_dir` | nanoGPT | Where the checkpoint lives. |
| `always_save_checkpoint` | nanoGPT | Save even when val loss did not improve. |
| `--save-every` | nanochat | Checkpoint interval; -1 means only at the end. |
| `--resume-from-step` | nanochat | Step to resume from; -1 disables. |
| `--model-tag` | nanochat | Checkpoint subdirectory name; defaults to `d<depth>`. |
| `--load-optimizer` | `chat_sft.py` | Warm-start optimizer state from pretraining. |

## How it connects

- Saves the model from §04/§06 and the optimizer from §07.
- Runs inside the loop (§08).
- The data-loader state it stores is from §03.
- The evaluation that decides "best" is §10.

## Not confirmed

- Resuming a nanochat run with a different world size: the optimizer shards are per rank and world-size dependent, so the shapes would not match. This follows from the code (no guard exists), but it was not tried in a run.
