# 214 — Checkpointing infrastructure

**Part:** Deep Learning > Training Lifecycle & Reuse — Checkpoints, Curricula, Transfer, PEFT, Distillation
**Status:** done
**Method:** Search → deep-read primary docs (PyTorch, Orbax, DeepSpeed, Megatron-LM, HF, safetensors) → source notes → report

## Idea

A checkpoint is the full state a training job needs to come back exactly where it stopped: weights, optimizer moments, scheduler, scaler, step counter, RNG states and the data position. The infrastructure around it decides *what* to write, *when*, *where*, and *how to make it trustworthy*. At scale this is not a side feature: a 70B model with Adam is roughly 780 GB per checkpoint, and at 16K GPUs failures arrive hourly, so the checkpoint path is both a large storage bill and the difference between losing minutes and losing weeks of compute (NVIDIA: https://developer.nvidia.com/blog/cut-checkpoint-costs-with-about-30-lines-of-python-and-nvidia-nvcomp; Llama 3: https://arxiv.org/html/2407.21783v3).

Keep one mental model: **a checkpoint is a transaction**. It either loads completely and correctly, or it does not exist. Everything below follows from that.

## 1. Checkpoint composition

A resumable checkpoint holds everything the next step depends on (Nodus: https://www.nodus-compute.ai/blog/save-and-resume-pytorch-checkpoints):

| Piece | Why it is needed | Typical dtype |
| --- | --- | --- |
| Model weights + buffers | The parameters themselves; buffers include running stats | BF16/FP16 or FP32 |
| Optimizer state | Adam keeps first and second moments per parameter | FP32 |
| LR scheduler | Where you are in warmup/decay | Python floats |
| Grad scaler | Loss scale for FP16 mixed precision | one float |
| Step / epoch | Bookkeeping and checkpoint naming | int |
| RNG states | Dropout masks, data shuffling, init | Python, NumPy, torch, CUDA per rank |
| Data loader position | Which batch comes next | int + sampler state |
| Config, tokenizer, data version | Reproduce the run, not just the weights | files |

**Size is dominated by optimizer state.** Mixed-precision Adam keeps about 16 bytes per parameter in memory and writes about 14 bytes per parameter to disk: BF16 weights (2) + FP32 master copy (4) + Adam m (4) + v (4) (HF memory anatomy: https://huggingface.co/docs/transformers/en/model_memory_anatomy). So a 7B model is roughly 100 GB per checkpoint and a 70B model roughly 0.8–1 TB depending on what is stored; 12 of those 14 bytes are optimizer state. That single fact explains most checkpoint infrastructure: people shrink optimizer state (sharding, compression, model-only exports) far more often than they shrink weights.

**Two file formats, two jobs.** `torch.save` pickles a dict of tensors and arbitrary Python objects; it is the usual format for *resumable* state. Safetensors is the usual format for *published* weights: 8-byte little-endian header length, a JSON header with `dtype`, `shape`, `data_offsets` (plus optional `__metadata__`), then raw tensor bytes (https://huggingface.co/docs/safetensors). It cannot execute code on load and can be memory-mapped, so it is the safe, fast format for inference and sharing. Large models are sharded with an index file `model.safetensors.index.json` whose `weight_map` maps each parameter name to its shard, and HF `save_pretrained` shards automatically above 10 GB (default 5 GB per shard) (https://huggingface.co/docs/transformers/main/en/big_models).

**Loading is a security boundary.** Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which restricts the unpickler to tensors and primitive types and blocks dynamic imports; it narrows but does not eliminate risk (it does not stop denial-of-service payloads) (https://docs.pytorch.org/docs/main/notes/serialization.html). Rule: load resumable checkpoints only from your own trusted store; use safetensors for anything that came from elsewhere.

## 2. Checkpoint strategy

Checkpointing trades saved work against wasted time and storage. Save too rarely and a crash costs hours; save too often and you spend the run writing.

The classic answer is the **Young/Daly formula**: with mean time between failures `MTBF` (μ) and checkpoint cost `C`, the optimal period is

```
W = sqrt(2 · μ · C)
```

and the fraction of time wasted at the optimum is about `sqrt(2C/μ)` (https://dl.acm.org/doi/fullHtml/10.1145/3549206.3549328). Intuition: the expected lost work per interval grows with `W`, while checkpoint overhead per interval shrinks with `W`; the product is minimized in the middle. If a checkpoint takes 2 minutes and the cluster MTBF is 3 hours, the optimal interval is about 27 minutes.

Practical strategy layers on top of the formula:

- **Async saves.** Write to host memory (or a fast local disk), then let a background thread upload while training continues. PyTorch DCP does this with `async_save` (https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html); Orbax does the same with `AsyncCheckpointer` and waits only at the blocking portion (https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html).
- **Two cadences.** Frequent *rolling* checkpoints for recovery, rare *milestone* checkpoints for posterity (and for evaluation). Torchtitan, for example, keeps resumable `step-N` directories and writes model-only exports separately, because an export cannot resume training (https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/checkpointer/README.md).
- **Retention limits.** Keep the last N plus the best, or a time-based policy. Orbax `CheckpointManager` exposes `max_to_keep`, `keep_period` (keep every multiple of a step) and `best_fn`/`best_mode` (https://deepwiki.com/google/orbax/2.2-checkpointmanager). Ray Train's `CheckpointConfig(num_to_keep=2)` does the same by score (https://docs.ray.io/en/latest/train/user-guides/checkpoints.html).
- **Model-only at the end.** A final export is far smaller and usually all anyone needs; it just must not be mistaken for a resumable checkpoint.

The real test of a strategy is not the save, it is the restore: measure recovery time end to end, including queue time for a replacement node.

## 3. Best validation checkpoints

Training rarely ends at the last step with the best weights. Two separate things are usually conflated:

1. **Recovery checkpoint** — always the latest, chosen for speed, not quality.
2. **Best checkpoint** — chosen by a validation metric, kept for evaluation and release.

The HF Trainer is a good reference implementation: `save_strategy` (`no | epoch | steps | best`), `save_total_limit` (rotates old ones but always keeps the best), and `load_best_model_at_end=True`, which requires the save and eval cadences to match (`save_steps` a multiple of `eval_steps`) so the best model is actually still on disk when training ends (https://github.com/huggingface/transformers/blob/main/src/transformers/training_args.py). `EarlyStopping` in Keras adds `patience` and `min_delta`, and stops when the monitored metric does not improve (https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping).

Gotchas that bite:

- **Metric noise.** A single noisy eval can crown a lucky checkpoint. Use enough validation data, or smooth (e.g. compare a running best over k evals).
- **Which metric.** Loss vs task metric vs a composite; decide before the run starts, and record it with the checkpoint.
- **Evaluation cost.** Evals are often more expensive than saves; cadence them independently (eval every N steps, save every M).
- **The final checkpoint is not the best one.** Always export both, labeled.

## 4. Training resumption

A checkpoint that restores weights but not the rest is a *warm start*, not a resume. Exact resumption needs all of the state from section 1, restored in the right order (optimizer after model, scaler and scheduler after optimizer, RNG after everything that consumed randomness) (https://www.nodus-compute.ai/blog/save-and-resume-pytorch-checkpoints).

Things that silently break resume:

- **RNG streams.** Python `random`, NumPy and torch CPU, plus one CUDA generator *per rank*. Miss one and the dropout masks and shuffle order diverge.
- **Data position.** Sampler epoch/step, or the position in a streaming dataset; with a shuffling buffer you must save the buffer, not just the index.
- **Non-serializable state.** Compiled models, fused optimizers, gradient scaler on CPU offload; `state_dict()` from `torch.distributed.checkpoint.state_dict` handles the FQN mapping for model and optimizer in distributed settings (https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html).
- **Config drift.** Resuming with a different batch size, dataset revision or code version can be "successful" and wrong. Hash the config and data version into the checkpoint metadata and refuse to resume on mismatch.

Verify by **equivalence**, not by "it loaded": run 20 steps, resume, and compare the next losses against the uninterrupted run (same seed, same data). They should match to floating-point tolerance.

## 5. Fault tolerance

At scale, failures are the normal case. Llama 3 405B on up to 16K H100s had 466 interruptions in 54 days of training, 419 of them unexpected, roughly one every three hours, and still kept over 90% effective training time (https://arxiv.org/html/2407.21783v3). GPU failures dominate, but memory errors, network flaps, storage stalls and preemption all count.

The pieces:

- **Supervision and restart.** TorchElastic (`torchrun --max-restarts`) treats a failure as a membership change and restarts the job from the last checkpoint; `--nnodes MIN:MAX` makes it elastic (https://docs.pytorch.org/docs/main/elastic/quickstart.html). On SLURM, preemption signals (`SIGTERM` with a grace window) should trigger an immediate checkpoint.
- **Atomic publication.** Write to a temp directory on the same filesystem, `fsync` the files, `fsync` the directory, then `os.replace` into the final name (https://calvin.loncaric.us/articles/CreateFile.html). Readers must only accept a checkpoint with a completion marker or manifest, otherwise a half-written directory looks valid.
- **Integrity checks.** Before resume: all shards present per the manifest, checksums match, and the stored parallelism topology is either compatible or reshardable (https://www.min.io/learn/a-practitioners-guide-distributed-training-checkpoint-storage). Recover from the newest *valid* checkpoint, never the newest one blindly.
- **Heterogeneous failures.** Node loss, rack loss and storage loss have different recovery speeds, which motivates tiered designs: keep a fast local copy for node failures and a durable remote copy for the rest (TierCheck: https://arxiv.org/html/2605.17821).

Track a reliability metric: successful-recovery rate and mean time to restore. A checkpoint system nobody has restored from is untested.

## 6. Distributed checkpointing

With FSDP/ZeRO/Megatron, no single rank holds the whole model, so a naive `torch.save` either gathers everything on rank 0 (slow, memory-hungry) or writes an unusable pile of rank-local shards.

**PyTorch DCP** (`torch.distributed.checkpoint`) is the reference design: every rank writes its own shard in parallel, and the checkpoint is stored as logical keys plus a metadata file, so it can be **resharded at load time** onto a different world size or different parallelism (https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html). It also supports in-place load (allocating into existing tensors), which keeps peak memory flat. Writers are pluggable: `FileSystemWriter` for local/NFS, `FsspecWriter` for any fsspec filesystem, and an S3 writer from the AWS connector (https://github.com/awslabs/s3-connector-for-pytorch).

**FSDP** exposes three state-dict modes: `FULL_STATE_DICT` (gather; use `FullStateDictConfig(offload_to_cpu=True, rank0_only=True)` to avoid OOM), `SHARDED_STATE_DICT` (each rank saves its shard) and `LOCAL_STATE_DICT` (raw, not portable) (https://docs.pytorch.org/docs/main/fsdp.html). The first is simple and slow; the second is the scalable default with DCP.

**Megatron-LM** stores distributed checkpoints in its `torch_dist` format (a DCP-compatible layout identified by a `.metadata` file) and still reads legacy `torch` (`mp_rank_*`) checkpoints, converting on load (https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/checkpointing.py). **DeepSpeed** has *universal checkpointing*: save a normal ZeRO checkpoint, convert it once to Universal format, then load it under a different parallelism degree or even a different optimizer (https://www.deepspeed.ai/tutorials/universal-checkpointing).

The design rule: **store logical parameter names, not rank ownership.** Topology is a runtime property; the checkpoint should outlive it.

## 7. Cloud storage

Checkpoint I/O is a bandwidth problem, and object storage (S3/GCS/Azure Blob) is cheap and durable but has high per-request latency and no atomic rename across large directories.

What works in practice:

- **Stage then drain.** Write to node-local NVMe (fast, bursty), then upload asynchronously to object storage. Global storage only needs to absorb the average drain rate, not the peak write rate; in one 800B run the interval was 40 minutes and the median write 3.6 minutes, about 9% overlap, draining at 50–200 GB/s (https://www.vastdata.com/blog/optimizing-checkpoint-bandwidth-for-llm-training).
- **Parallelism.** Object stores reward many concurrent PUTs; DCP's per-rank shards fit that model naturally.
- **Tiering and lifecycle.** Keep recent checkpoints hot, move milestones to cheaper tiers, expire the rolling ones with lifecycle rules (https://www.min.io/learn/a-practitioners-guide-distributed-training-checkpoint-storage).
- **Shrink the bytes.** Compression (zstd via a custom DCP writer cut size about 22%: https://pytorch.org/blog/reducing-storage-footprint-and-bandwidth-usage-for-distributed-checkpoints-with-pytorch-dcp) and incremental/delta checkpointing (store changes against a baseline: https://www.vldb.org/pvldb/vol18/p1049-du.pdf) both attack the same bill.

Cost sanity check: 782 GB per checkpoint every 30 minutes is 1.13 PB/month for a 70B model, and a synchronous write can cost more in idle GPU hours than the storage itself (https://developer.nvidia.com/blog/cut-checkpoint-costs-with-about-30-lines-of-python-and-nvidia-nvcomp).

## 8. Experiment organization

Checkpoints multiply: many runs × many steps × several variants. Without a scheme, disk fills and nobody can tell which file is which.

```mermaid
flowchart LR
  A["run id<br/>date-tag-hash"] --> B["checkpoints/<br/>step-N (rolling)"]
  A --> C["exports/<br/>step-N (model only)"]
  A --> D["manifest.json<br/>config + data + git sha"]
  B --> E["artifact registry<br/>W&B / MLflow"]
  C --> E
  D --> E
  E --> F["model registry<br/>best / released"]
```

Working conventions:

- **One run, one immutable id.** Include a timestamp, a short tag and a config hash: `2026-03-04-llama3b-lr2e4-7f3a`. Never reuse a name.
- **Directory layout by kind.** `checkpoints/step-N` (resumable), `exports/step-N` (model only), `evals/step-N.json`. Never mix them.
- **A manifest per checkpoint.** Git commit, config, dataset version, tokenizer, metric at save time, topology. Directory hashing (sorted paths + sizes + SHA-256) makes a checkpoint verifiable (https://github.com/adybag14-cyber/Abliteration/blob/main/docs/experiment-provenance.md).
- **A registry for lineage.** W&B artifacts version and alias them (`:latest`, `:best`), and support incremental versions that re-index only changed files (https://docs.wandb.ai/models/artifacts/create-a-new-artifact-version); MLflow's model registry separates "logged artifact" from "promoted model" (https://mlflow.org/docs/latest/ml/model-registry/tutorial).
- **Data versioning separately.** DVC tracks large data and models by hash and pushes them to a remote, keeping Git for code (http://doc.dvc.org/user-guide/data-management/remote-storage).

The payoff: "which checkpoint produced this number?" is answered by a lookup, not by archaeology.

## Common pitfalls

- Saving on rank 0 only, then discovering the checkpoint cannot be loaded at a different world size.
- No completion marker: a killed write looks like a valid checkpoint.
- Restoring weights without optimizer/RNG/data position, calling it a resume, and chasing a phantom loss jump.
- Keeping every checkpoint: a few runs fill the disk and the next save fails mid-training.
- `save_total_limit` with `load_best_model_at_end` and mismatched save/eval cadence: the best model is deleted before the end.
- Trusting `torch.load` on a downloaded file.
- Testing the save path daily and the load path never.

## Sources

- PyTorch DCP tutorial: https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html
- PyTorch async DCP: https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html
- PyTorch FSDP: https://docs.pytorch.org/docs/main/fsdp.html
- PyTorch serialization semantics: https://docs.pytorch.org/docs/main/notes/serialization.html
- TorchElastic quickstart: https://docs.pytorch.org/docs/main/elastic/quickstart.html
- Torchtitan checkpointer: https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/checkpointer/README.md
- Orbax async checkpointing: https://orbax.readthedocs.io/en/latest/guides/checkpoint/async_checkpointing.html
- Orbax CheckpointManager: https://deepwiki.com/google/orbax/2.2-checkpointmanager
- DeepSpeed universal checkpointing: https://www.deepspeed.ai/tutorials/universal-checkpointing
- Megatron-LM checkpointing: https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/checkpointing.py
- HF Trainer args: https://github.com/huggingface/transformers/blob/main/src/transformers/training_args.py
- HF big models: https://huggingface.co/docs/transformers/main/en/big_models
- HF memory anatomy: https://huggingface.co/docs/transformers/en/model_memory_anatomy
- Safetensors: https://huggingface.co/docs/safetensors
- Llama 3 herd: https://arxiv.org/html/2407.21783v3
- Young/Daly overview: https://dl.acm.org/doi/fullHtml/10.1145/3549206.3549328
- DCP compression: https://pytorch.org/blog/reducing-storage-footprint-and-bandwidth-usage-for-distributed-checkpoints-with-pytorch-dcp
- Incremental checkpoints: https://www.vldb.org/pvldb/vol18/p1049-du.pdf
- NVIDIA checkpoint costs: https://developer.nvidia.com/blog/cut-checkpoint-costs-with-about-30-lines-of-python-and-nvidia-nvcomp
- Checkpoint bandwidth: https://www.vastdata.com/blog/optimizing-checkpoint-bandwidth-for-llm-training
- MinIO practitioner's guide: https://www.min.io/learn/a-practitioners-guide-distributed-training-checkpoint-storage
- TierCheck: https://arxiv.org/html/2605.17821
- S3 connector: https://github.com/awslabs/s3-connector-for-pytorch
- Ray Train checkpoints: https://docs.ray.io/en/latest/train/user-guides/checkpoints.html
- Keras EarlyStopping: https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping
- W&B artifacts: https://docs.wandb.ai/models/artifacts/create-a-new-artifact-version
- MLflow model registry: https://mlflow.org/docs/latest/ml/model-registry/tutorial
- DVC remote storage: http://doc.dvc.org/user-guide/data-management/remote-storage
- Atomic file creation: https://calvin.loncaric.us/articles/CreateFile.html
- Resume PyTorch checkpoints: https://www.nodus-compute.ai/blog/save-and-resume-pytorch-checkpoints
