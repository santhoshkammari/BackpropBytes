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

### 8. ShardedTensor in detail

`ShardedBase` (`mapping.py:46`) is the contract every entry in a sharded state dict satisfies: a `key`, some `data`, a `replica_id`, plus `validate_metadata_integrity()` and `without_data()` (which returns the same object with `data=None`, for metadata-only exchange).

`ShardedTensor.validate_metadata_integrity()` (`:108`) is not cosmetic. It raises unless:

- `data.dtype == dtype`, and `data.shape == local_shape` (unless it is a flat tensor).
- `len(global_shape) == len(global_offset)`.
- `len(local_shape) + prepend_axis_num == len(global_shape)`.
- For a regular grid (`axis_fragmentations` set), every global offset is divisible by the local shape on that axis (`:139`).
- `flattened_range` is not used (`:145`).

A malformed shard therefore fails when it is described, not when it is written.

`from_rank_offsets()` (`:170`) is the constructor most modules use. Each `(axis, rank_offset, fragmentation)` triple says: if this axis is cut into `fragmentation` pieces, my data is piece `rank_offset`. The method fills in `global_shape[axis] = fragmentation × local_axis_shape` and `global_offset[axis] = rank_offset × local_axis_shape`. Axes below `prepend_axis_num` have local shape 1 and exist only to make the global tensor's rank match.

Smaller helpers complete the type: `local_chunk_offset_in_global()` (`:153`) converts an element offset into a chunk coordinate, `narrow(dim, start, length)` (`:242`) is `torch.narrow` lifted to sharded tensors (returning a list, because a flat tensor may need to be split), and `init_data(device, init_fn)` (`:227`) allocates the local buffer when `data` is `None`, which is exactly what the load template needs.

`ReplicaId` is a tuple with one entry per axis, `None` or an integer. `is_main_replica()` (`:302`) is true when every entry is 0. Only the main replica writes on save and reads on load; the other replicas are logical copies.

The two sibling types are `ShardedObject` (`:340`) for non-tensor state (a piece of `args`, RNG state, the common state dict) which is sharded by `global_shape`/`global_offset` like a tensor, and `ShardedTensorFactory` (`:418`) for tensors that only exist in assembled form: `build()` turns local pieces into the object to save, and the merge step runs the reverse on load. `LocalNonpersistentObject` (`:322`) is state that must live in memory but is never written to disk.

### 9. The save and load algorithms

`serialization.save()` (`:364`) documents its seven steps and the code follows them:

1. Apply factories (turn `ShardedTensorFactory` entries into real sharded tensors).
2. Extract and discard `LocalNonpersistentObject` entries.
3. Extract every `ShardedBase` into a separate dict.
4. Everything else is "common" state: rank 0 collects it and it is saved as a single `ShardedObject(key="common_state", replica_id=rank)` (`:453`). In older checkpoints this was a separate `common.pt`; `_legacy_common_state_exists()` (`:208`) still detects that.
5. Sharded objects are saved with the tensors.
6. The sharded tensors are handed to the strategy.
7. `metadata.json` is written with the backend and version (`save_config`).

Two flags change the tail. With `async_sharded_save`, step 6 returns an `AsyncRequest` and the caller schedules it; steps 5 and 7 are appended as finalize functions, so `metadata.json` only appears once the checkpoint is complete (`:461`). With `verify_integrity`, every file is hashed (the hashing is split across ranks, rank 0 writes the manifest, `:469`).

`serialization.load()` (`:78`) is the mirror:

1. Load the common state dict first; it becomes the base of the returned dict.
2. Apply factories to the template.
3. Extract `LocalNonpersistentObject` and merge it in.
4. Optionally load `ShardedObject`s.
5. Load the `ShardedBase` entries through the strategy, apply the factory merges, and merge into the common dict.

One detail worth knowing: before any of this, FP8 tensors in the template are dequantized (`force_all_tensors_to_non_fp8`, `:156`). Otherwise a high-precision checkpoint loaded into an FP8 model would round-trip through FP8, and delayed-scaling amax history would be corrupted. The inference path can instead stream the dequantization (`stream_ckpt_dequant`), quantizing each destination in place from a per-tensor scratch buffer.

### 10. `torch_dist` on top of torch.distributed.checkpoint

`TorchDistSaveShardedStrategy` (`strategies/torch.py:803`) is a translation layer, not a format of its own:

1. Rename MCore keys to PyTorch checkpoint keys (`_replace_state_dict_keys_with_sharded_keys`), keeping a mapping to rename them back on load.
2. Convert each MCore `ShardedTensor` into a PyTorch `ShardedTensor` (`sharded_tensor_to_torch_sharded_tensor`).
3. Save with `torch.distributed.checkpoint.save()` using `MCoreSavePlanner` (a `DefaultSavePlanner` subclass) and a `FileSystemWriterAsync` writer.

The constructor knobs matter in practice: `keep_only_main_replica` (default true) lets MCore's replica-aware deduplication decide what to write, instead of PyTorch's, which cannot see MCore replica ids; `thread_count` multiplies the number of output files (saving ranks × threads); `separation_hint` sends all tensors with a given key prefix to a separate file (useful to isolate optimizer state); `cpu_shm_mode` copies GPU tensors into CPU shared memory in the training process before the async worker sees them, avoiding CUDA IPC handles in the worker; and `cached_metadata` reuses the save plan and global metadata between iterations when the checkpoint structure is stable (`cached_central_plan`, `cached_local_plan`, `cached_global_metadata`, `:847`). `TorchDistLoadShardedStrategy` (`:1035`) does the reverse translation and can cache the checkpoint metadata as well.

### 11. Fully parallel save and load

The naive save has each rank write its own shards, but the shard counts are wildly uneven: a PP stage with more layers, or an EP rank with more experts, writes far more than its peers, while other ranks hold identical replicas and write nothing. The wall clock is set by the slowest writer.

`FullyParallelSaveStrategyWrapper` (`strategies/fully_parallel.py:46`) fixes that without moving tensor data:

1. Every rank exchanges only **metadata** (which shards it holds, and under which replica ids).
2. A greedy algorithm (`distribute_shards_to_ranks`) assigns each shard to a rank so that the bytes written per rank are as even as possible, exploiting the fact that any replica can write the same content.
3. The chosen rank gets `replica_id = 0` for its assigned shards and every other replica gets `1`, so the base strategy writes exactly the assigned ones.

The distribution can be cached between saves (`do_cache_distribution`) and even persisted to disk (`pg_cache_path`, `pg_cache_create`), which skips the metadata collective on later runs. On load, `FullyParallelLoadStrategyWrapper` (`:163`) does the same for reads and then exchanges the loaded tensors with one of three algorithms: `broadcast`, `gather_object` or `gather_rounds` (`exchange_algo`, `:194`). Note the docstring's caveat: a load distribution cannot be reused as a save distribution, because the two are not symmetrical.

### 12. Validation, strictness and integrity

`determine_global_metadata()` (`validation.py:480`) strips the data from every local shard and `all_gather_object`s it, producing one global picture. `validate_sharding_integrity()` (`:365`) then checks that every shard of every global tensor is accessed exactly once as a main replica (`:408`), and that sharded objects do not overlap (`:460`). This catches the classic resharding bug: two ranks claiming the same region, and a hole nobody fills.

On load, the requested template and the stored checkpoint are compared key by key. `StrictHandling` (`:47`) decides the response:

| Value | Behavior |
| - | - |
| `ASSUME_OK_UNEXPECTED` | Default. No check, no cost; unexpected keys are assumed fine. |
| `LOG_UNEXPECTED` / `LOG_ALL` | Log unexpected, or both missing and unexpected, keys. |
| `RAISE_UNEXPECTED` / `RAISE_ALL` | Raise on unexpected, or on any mismatch. |
| `RETURN_UNEXPECTED` / `RETURN_ALL` | Return the mismatch keys alongside the state dict. |
| `IGNORE_ALL` | Silently drop mismatches. |

The check is `_determine_missing_and_unexpected_keys()` (`:239`), and `adjust_non_strict_load()` (`:218`) removes the unexpected entries from the template before loading. Separately, if the checkpoint was saved with `verify_integrity`, the manifest of SHA-256 hashes is rechecked on load (`verify_integrity_manifest`, `:689`), which detects bit rot or a partially written file.

### 13. The resharding planner and refit execution

Resharding moves weights between two live models with different parallelism, with no disk in between. The design is deliberately decentralized: every rank all-gathers parameter metadata (name, mesh, partition sizes and strides, dtype, owner rank), replays the same deterministic schedule, and keeps only the ops that involve it. No rank computes the whole plan.

`build_tensor_reshard_specs()` (`planner.py:793`) processes one parameter at a time:

- Destination metadata is grouped by `(resolved_name, mesh)` (`:801`).
- Stacked experts are handled first (`_build_stacked_expert_specs`, `:810`), so expert weights are transferred as stacks instead of one tensor per expert.
- The source mesh is chosen among replicas (`select_src_metadata_balanced`, `:840`).
- Unsupported cases return a reason instead of a wrong plan: GTP shards (`:822`), overlapping source and destination meshes (`:863`), mismatched dtypes (`:867`), fused expert tensors with no global expert index (`:872`), mixed strided/plain TP layouts (`:846`).
- `_native_parameter_parts()` (`:556`) splits each parameter into contiguous pieces, and `_emit_lcm_block_ops()` (`:119`) emits copies whose block size is the least common multiple of the source and destination shard sizes, so any TP ratio is expressible as whole-block copies.

The public entry points are `build_centralized_reshard_plan()` (`:1184`), `build_local_reshard_plan()` (`:1117`) and `build_plan_from_rosters()` (`:1050`).

`execute_reshard_plan()` (`execution.py:471`) runs it. Ops are grouped into batches by a byte budget (`execution_batch_bytes`, `_get_execution_batches`, `:290`), each batch is submitted to a `CopyService` as sends and receives, and the function supports `src_module=None` (receive only), `dst_module=None` (send only) or both (collocated) (`:485`). Persistent buffers are refit alongside parameters (`:503`), quantized parameters get BF16 staging when needed (`:533`), and after the last batch the destination caches are refreshed and a barrier runs (`:513`).

The copy services are interchangeable transports: `nccl` (GPU P2P through torch.distributed), `nccl_m2n` (hierarchical transfer across groups), `gloo` (CPU staged), `nvshmem` (pipelined GPU-to-GPU) and `nixl`. `transforms.py` adds format conversion on the wire; `MXFP8ReshardTransform` is the main one, and `prepare_swap_model_weights()` (`refit.py:364`) quantizes the destination once while its parameters are still BF16 and caches the transform on the plan, so later `swap_model_weights()` calls pick it up automatically (`:510`).

For disaggregated inference, `num_dst_pools` / `dst_pool_index` let one training model refit several disjoint destination pools: each pool gets one collective pass, and a rank is a pure source during the other pools' passes (`:466`). The failure semantics are explicit and worth repeating: the transfer is **not transactional**. If a backend fails mid-way, earlier batches may already be visible in the destination, so the caller must keep the destination quiesced, discard that weight generation, close the service and retry (`:443`).

### 14. Checkpoint policy: what, when and how long

`training/checkpoint_manager.py` decides *when* to save, `training/checkpointing.py` decides *what*, and the tracker file decides *where to resume from*.

- `CheckpointManager` owns `save_interval` and `save_retain_interval`, and `_should_delete_previous_checkpoint()` removes old iteration directories so the save root does not grow without bound.
- The tracker `latest_checkpointed_iteration.txt` is read by `read_metadata()` (`:571`) on resume; `release` marks a release checkpoint, which loads the args but not the optimizer.
- `save_checkpoint()` (`:811`) builds the checkpoint name from iteration, TP rank, PP rank and EP rank, gathers RNG state per rank with a key prefix, and optionally hands the write to `checkpoint.async_save` so training continues while the data drains to disk.
- Non-persistent checkpoints are a second tier: global ones are rotated (only the last is kept), local ones live on node-local storage and are managed by `LocalCheckpointManager`. The first gives a fast restart after a job crash, the second the fastest after a node failure, at the cost of portability.
- On resume, `load_args_from_checkpoint()` can restore the model, optimizer and training sections from the stored args, so a run comes back with the same architecture and parallelism even if the CLI is incomplete.
- `consumed_samples = iteration × global_batch_size` connects the checkpoint to the data pipeline of §11.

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
