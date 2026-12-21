# 12. Checkpointing and resharding

> Scope: `megatron/core/dist_checkpointing/` (`serialization.py`, `mapping.py`, `validation.py`, `strategies/torch.py`, `strategies/fully_parallel.py`, `gpt_checkpoint_interop.py`, `optimizer.py`, `tensor_aware_state_dict.py`), `megatron/core/resharding/` (`planner.py`, `execution.py`, `refit.py`, `copy_services/`), `megatron/training/checkpointing.py`, `megatron/training/checkpoint_manager.py`, `tools/checkpoint/`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    M["model, optimizer, scheduler, RNG"] --> SS["sharded_state_dict(): ShardedTensor per param"]
    SS --> GS["global metadata: every rank's shard, shape, offset, replica"]
    GS --> PLAN["plan: which rank reads or writes which shard"]
    PLAN --> ST["strategy: torch_dist save / load"]
    ST --> FS["per-rank files + common metadata"]
    FS --> L["load template: same ShardedTensor keys"]
    L --> R["reshard across TP/PP/EP/DP changes"]
    R --> T["target model"]
    F["fully parallel wrapper"] --> ST
    A["async save (nvrx)"] --> ST
```

A Megatron checkpoint is not a dump of each rank's tensors. Each tensor is described as a slice of a **global** tensor, and the checkpoint stores those global descriptions plus the local data. That is why the same checkpoint can be loaded into a different TP/PP/EP layout.

## What this part does

**Inputs:** the live model, optimizer, scheduler, RNG state and iteration; on load, a checkpoint directory and the current run's sharded state dict as a template.

**Outputs:** a checkpoint directory (`torch_dist` by default) containing model, optimizer, scheduler, RNG, args and metadata; on load, the same state restored into the model, plus the iteration to resume from.

The subsystem has three layers:
1. **Description** (`mapping.py`): how a local tensor declares its place in a global tensor.
2. **Serialization** (`serialization.py` + `strategies/`): how the descriptions are exchanged, planned and written or read.
3. **Policy** (`training/checkpointing.py`): what to save, when, in which format, and how to resume.

## File map

| Path | What it is |
| - | - |
| `dist_checkpointing/mapping.py` (539 lines) | `ShardedTensor`, `ShardedObject`, `ShardedTensorFactory`, `LocalNonpersistentObject`, `ReplicaId`, `is_main_replica`. |
| `dist_checkpointing/serialization.py` (485 lines) | `save()` and `load()` entry points; default strategies; strict handling. |
| `dist_checkpointing/validation.py` (727 lines) | `StrictHandling` enum, `determine_global_metadata()`, `validate_integrity_and_strict_load()`, integrity manifests. |
| `dist_checkpointing/strategies/torch.py` | `TorchDistSaveShardedStrategy`, `TorchDistLoadShardedStrategy`: the `torch_dist` format on top of `torch.distributed.checkpoint`. |
| `dist_checkpointing/strategies/fully_parallel.py` | `FullyParallelSaveStrategyWrapper`: redistributes the save so every rank writes an equal share without moving tensor data. |
| `dist_checkpointing/gpt_checkpoint_interop.py` | Retarget a GPT checkpoint onto a `HybridModel` (and back) at load time. |
| `dist_checkpointing/optimizer.py` | Helpers to shard optimizer state as part of the same checkpoint. |
| `dist_checkpointing/tensor_aware_state_dict.py` | State dict helpers that keep tensor identity (for quantized/grouped tensors). |
| `resharding/planner.py` (1200+ lines) | Build a transfer plan between two parallelism layouts from gathered parameter metadata. |
| `resharding/shard_planner.py` | Logical-coordinate planner for TP × GTP weight shards. |
| `resharding/execution.py` | Submit send/recv ops to a copy service, handle writebacks. |
| `resharding/refit.py` | `swap_model_weights`, `prepare_swap_model_weights`: the high-level API used by RL loops. |
| `resharding/copy_services/` | Transports: `nccl`, `nccl_m2n`, `gloo`, `nvshmem`, `nixl`. |
| `training/checkpointing.py` (4400+ lines) | `save_checkpoint()`, `load_checkpoint()`, `generate_state_dict()`, RNG state, dataloader state, non-persistent checkpoints, legacy loaders. |
| `training/checkpoint_manager.py` | `CheckpointManager`, `LocalCheckpointManager`: when to save, which checkpoints to keep. |
| `tools/checkpoint/` | Offline tools: `convert.py` (HF ↔ Megatron), `checkpoint_inspector.py`, `dist_checkpoint_io.py`, `hybrid_conversion.py`, `gpt_hybrid_conversion.py`, HF loaders/savers, `weighted_merge.py`. |

## How it works, step by step

### 1. Describing a checkpoint: ShardedTensor

Every module implements `sharded_state_dict()` (section 07), which returns a nested dict of `ShardedTensor` (weights), `ShardedObject` (non-tensor state) and `ShardedTensorFactory` (tensors that must be assembled before saving).

`ShardedTensor` (`mapping.py:64`) is a dataclass:

| Field | Meaning |
| - | - |
| `key` | Unique global name, e.g. `decoder.layers.0.self_attention.linear_qkv.weight`. |
| `data` | The local tensor (or `None` for a metadata-only template). |
| `dtype`, `local_shape`, `global_shape`, `global_offset` | Where this shard sits. |
| `axis_fragmentations` | How many shards each axis is cut into (regular grid) or `None`. |
| `replica_id` | Which copy this is when tensors are replicated (TP/DP replicas). |
| `prepend_axis_num` | Extra leading axes (for fused/split parameters). |
| `allow_shape_mismatch` | For flexible shapes such as padded vocabs. |

`from_rank_offsets()` (`:170`) is the usual constructor: give a rank offset per axis and it computes the global offset and shape from the local shard. `is_main_replica()` decides which replica actually writes to disk; replicas are otherwise identical copies.

Because the key is global and independent of the rank layout, the same key can be produced under a different TP degree with a different `global_offset`. That is the whole basis of resharding.

### 2. Saving

`dist_checkpointing.save(sharded_state_dict, checkpoint_dir, strategy)` (`serialization.py`):

1. **Preprocess:** split the dict into `ShardedBase` entries and plain objects (`save_preprocess`). Validate each shard's metadata.
2. **Exchange metadata:** all ranks exchange their `ShardedTensor` descriptions (key, global shape, offsets, replica ids). `determine_global_metadata()` (`validation.py:480`) merges them into one global picture and validates that the shards tile each global tensor exactly once per replica.
3. **Plan:** with `torch_dist`, the `TorchDistSaveShardedStrategy` maps each shard to a write item for `torch.distributed.checkpoint`. By default each rank writes the shards it owns.
4. **Write:** tensor shards go to per-rank files (`.distcp`) plus a common `metadata.json`; common non-tensor objects go to `common.pt` (`COMMON_STATE_FNAME`).
5. **Optional wrappers:** `FullyParallelSaveStrategyWrapper` computes a more even distribution from metadata alone and moves shards between writers logically, so no rank sits idle on a skewed layout. `async_save` hands the writes to a background thread pool via NVIDIA Resiliency Extension (`nvrx`).

`load()` is the mirror image: the current run's sharded state dict (with `data=None`) is the **template**; the loader reads the checkpoint's metadata, plans which rank reads which stored shard, loads, and reshapes each shard into the local tensor's coordinates.

Formats (`--ckpt-format`):
- `torch` – legacy per-rank `mp_rank_xx/model_optim_rng.pt` files. No resharding.
- `torch_dist` – the default; distributed checkpointing with resharding.
- `torch_dcp` – native PyTorch DCP format, used with torch FSDP2.
- `fsdp_dtensor` – Megatron-FSDP/DTensor.

### 3. What goes in a checkpoint

`generate_state_dict()` (`training/checkpointing.py:1923`) assembles:

```
args                 # the run args, projected to the checkpoint-owned policy
checkpoint_version   # 3.1
parallel_state       # world size and DP size (torch_dist only)
iteration
model / model_i      # per model chunk: sharded_state_dict() or state_dict_for_save_checkpoint()
optimizer            # sharded (torch_dist) or plain state_dict
opt_param_scheduler
rerun_state_machine
rng_state            # per TP/PP/DP rank, with a key prefix
```

`save_checkpoint()` (`:811`) then:
- Chooses the directory: the run's save root, or a non-persistent one.
- Gets RNG state (`get_rng_state`) and rerun state.
- Builds the checkpoint name from iteration, TP rank, PP rank, EP rank.
- Uses `checkpoint.async_save` to overlap writing with training.
- Updates the tracker file `latest_checkpointed_iteration.txt` (`get_checkpoint_tracker_filename`, `:556`), which `read_metadata()` (`:571`) reads on resume (an integer, or `release` for a release checkpoint).
- Optionally keeps only the last N checkpoints (`_should_delete_previous_checkpoint`).

`checkpoint_version` lets the loader migrate old layouts (for example `fix_query_key_value_ordering` for pre-3.0 QKV layouts).

### 4. Resuming a run

`load_checkpoint()` (`:3032`) is a long policy function:
1. `read_metadata()` finds the latest iteration and whether it is a release checkpoint.
2. `load_args_from_checkpoint()` can restore the model/optimizer/training sections from the saved args, so a run resumes with the same architecture and parallelism even if the CLI omits them.
3. Build the run's sharded state dict **template** (`generate_state_dict` with `iteration` and no data).
4. `_load_base_checkpoint()` picks the format, then `dist_checkpointing.load()` reshards from the stored layout into the current one.
5. Load RNG state, scheduler step, dataloader state (`maybe_load_dataloader_state`, `:1853`), and rerun state.
6. Set `consumed_samples = iteration * global_batch_size`, so the data pipeline (section 11) resumes at the right offset.

Strict handling (`StrictHandling`, `validation.py:47`) controls what happens when the checkpoint has keys the model does not expect (or vice versa): `ASSUME_OK_UNEXPECTED` is the default; `RAISE_ALL`, `LOG_ALL`, `RETURN_ALL` and `IGNORE_ALL` are also available. Newer checkpoints can carry an integrity manifest that is verified on load.

### 5. Non-persistent checkpoints

Two kinds of checkpoints do not live forever:
- **Global:** written to the shared filesystem but rotated (only the last one is kept). Useful for a fast restart without filling the disk.
- **Local:** each rank writes its own portion to node-local storage (SSD, ramdisk), managed by `LocalCheckpointManager`. Fastest restart after a node failure, but not portable.

### 6. Resharding and refit

Resharding moves weights directly from one *live* model to another with a different parallelism layout, without going through disk. This is `megatron/core/resharding/` and its README describes the design:

```
refit.py        high-level API: swap_model_weights, caching, MXFP8 auto-detection
planner.py      every rank all-gathers metadata, replays the same deterministic schedule,
                keeps only its own ops
shard_planner   logical-coordinate planner for TP x GTP shards
execution.py    submits send/recv ops to a CopyService
copy_services/  nccl, nccl_m2n, gloo, nvshmem, nixl
transforms.py   format conversion hooks (e.g. BF16 -> MXFP8)
```

`build_tensor_reshard_specs()` (`planner.py:793`) turns the source mesh (TP, GTP, PP, EP, DP) into destination coordinates per parameter. Each rank keeps only its own transfer ops, so the plan is deterministic and needs no central coordinator. `swap_model_weights(src_model, target_model, refit_method="nccl")` is the API; the RL loop (section 15) calls it every rollout to refresh the inference policy.

### 7. Offline conversion tools

`tools/checkpoint/` runs outside a training job:
- `convert.py` – the HF ↔ Megatron converter (`--model-type`, loaders and savers in one plugin registry).
- HF loaders/savers: `loader_mixtral_hf.py`, `saver_hf_llava.py`, `saver_llava.py`, `schema_hf.py`.
- `checkpoint_inspector.py` – list the tensors and metadata of a checkpoint.
- `dist_checkpoint_io.py` – convert between legacy and distributed formats.
- `hybrid_conversion.py`, `gpt_hybrid_conversion.py`, `remap_gpt_dsa_to_mamba.py` – retarget across model families.
- `weighted_merge.py` – merge checkpoints with weights.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `ShardedTensor` | `mapping.py:64` | `key`, `data`, `dtype`, `local_shape`, `global_shape`, `global_offset`, `axis_fragmentations`, `replica_id`, `prepend_axis_num`. |
| `ShardedObject` | `mapping.py:340` | `key`, `data`, `global_shape`, `global_offset`, `replica_id`: non-tensor state (RNG, args pieces). |
| `ShardedTensorFactory` | `mapping.py:418` | `key`, `data`, `build()`: assemble on save, split on load (for fused params). |
| `StrictHandling` | `validation.py:47` | `ASSUME_OK_UNEXPECTED`, `LOG_UNEXPECTED`, `LOG_ALL`, `RAISE_UNEXPECTED`, `RAISE_ALL`, `RETURN_UNEXPECTED`, `RETURN_ALL`, `IGNORE_ALL`. |
| `TorchDistSaveShardedStrategy` | `strategies/torch.py` | `backend`, `thread_count`, `cached_global_metadata`. |
| `TransferOp` | `resharding/utils.py` | Source and destination rank, parameter, offsets, sizes, transform. |

## Pseudocode

```python
# ---------- save ----------
sd = {}                       # nested dict
sd["model"] = model.sharded_state_dict(metadata={"dp_cp_group": dp_cp})
sd["optimizer"] = optimizer.sharded_state_dict(sd)
sd["iteration"] = it
sd["rng_state"] = rng_state

save(sd, ckpt_dir, strategy=TorchDistSaveShardedStrategy()):
    tensors, common = save_preprocess(sd)
    global_meta = determine_global_metadata(all_ranks(tensors))    # validate tiling
    plan = plan_writes(global_meta, my_ranks)                       # torch.distributed.checkpoint
    write_my_shards(plan)                                           # .distcp files
    write_common(common)                                           # common.pt
    barrier()
    rank0: tracker.write(latest_iteration)

# ---------- load ----------
template = generate_state_dict(..., iteration=it)   # ShardedTensor with data=None
loaded = dist_checkpointing.load(template, ckpt_dir)
model.load_state_dict(loaded["model"])
optimizer.load_state_dict(loaded["optimizer"])
scheduler.load_state_dict(loaded["opt_param_scheduler"])
restore_rng(loaded["rng_state"])
consumed_samples = it * global_batch_size

# ---------- refit (no disk) ----------
plan = build_centralized_reshard_plan(src_meta, dst_meta)   # deterministic on every rank
for op in plan.ops_for_this_rank:
    copy_service.send_recv(op)                              # nccl / nvshmem / gloo
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--save`, `--load`, `--ckpt-format` | checkpoint section | Where and in which format (`torch`, `torch_dist`, `torch_dcp`, `fsdp_dtensor`). |
| `--save-interval`, `--save-retain-interval` | `CheckpointManager` | How often to save, and which to keep. |
| `--async-save` | `checkpoint.async_save` | Write in the background. |
| `--save-optim`, `--save-rng` | checkpoint section | What is included. |
| `--dist-ckpt-strictness` | `StrictHandling` | How to handle unexpected/missing keys. |
| `--non-persistent-ckpt-type`, `--non-persistent-ckpt-interval`, `--non-persistent-global-ckpt-dir`, `--non-persistent-local-ckpt-dir` | checkpoint section | Rotating and local checkpoints. |
| `--use-dist-ckpt`, `--fully-parallel-save` | checkpoint section | Distributed format and balanced writer distribution. |
| `--ckpt-convert-*` | `tools/checkpoint/convert.py` | Offline HF ↔ Megatron conversion. |

## How it connects

- **Gets from §02:** the rank layout (TP/PP/EP/DP) defines the replica ids and the sharded offsets in every `ShardedTensor`.
- **Gets from §05:** the optimizer shards over DP; `DistributedOptimizer.sharded_state_dict()` produces the DP-zero / reshardable state.
- **Gets from §07:** each module's `sharded_state_dict()` is where the global key and sharding are declared.
- **Gets from §09:** expert weights are sharded over EP, so an EP change reshard on load.
- **Gets from §10:** optimizer state and scheduler state are part of the checkpoint.
- **Gets from §11:** `consumed_samples` and dataloader state resume the data stream.
- **Gives to §14/§15:** RL refit uses the resharding planner; inference engine weight loading uses the same mapping ideas.

## Not confirmed

- I did not save or load a checkpoint. The flow is read from the code and the resharding README.
- `training/checkpointing.py` has many legacy and hybrid formats; I described the `torch_dist` main path and the general policy, not every branch.
- The exact on-disk file layout of `torch_dist` is owned by `torch.distributed.checkpoint`; Megatron adds the global-metadata exchange and strict validation around it.
- The copy services in `resharding/copy_services/` depend on optional libraries (NVSHMEM, NIXL); I read the interface, not each transport.
