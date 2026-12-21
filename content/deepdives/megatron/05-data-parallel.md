# 05. Data parallelism: DDP, the distributed optimizer and FSDP

> Scope: `megatron/core/distributed/` (`distributed_data_parallel.py`, `param_and_grad_buffer.py`, `finalize_model_grads.py`, `distributed_data_parallel_config.py`, `data_parallel_base.py`, `fsdp/`, `torch_fully_sharded_data_parallel.py`, `reduce_scatter_with_fp32_accumulation.py`, `param_gather.py`). Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    P["parameters of one model chunk"] --> B["_ParamAndGradBuffer: one flat param tensor, one flat grad tensor"]
    B --> K["buckets of ~bucket_size elements"]
    K --> H["backward hooks: bucket full?"]
    H -->|"yes"| RS["async reduce-scatter over DP (distributed optimizer)"]
    H -->|"yes"| AR["async all-reduce over DP (plain DDP)"]
    RS --> S["optimizer shard on each DP rank"]
    AR --> F["optimizer keeps full state on every DP rank"]
    S --> AG["param all-gather before forward"]
    AG --> P
```

Data parallelism (DP) replicates the model on several GPUs and gives each one a different micro-batch. Each replica computes its own gradients, and the gradients are averaged across the replicas before the optimizer step. That average is what makes the replicas stay identical.

Megatron-LM does not use PyTorch's `DistributedDataParallel` for this. It has its own DDP wrapper, with two goals: keep gradients in contiguous buffers, and overlap communication with the backward pass.

## What this part does

**Inputs:** the model, the DP process group, and a `DistributedDataParallelConfig`.

**Outputs:**
- Gradients in `main_grad` buffers, already reduced across DP replicas.
- Synchronized parameters after the optimizer step.
- Optional optimizer-state sharding (the "distributed optimizer").

The three data-parallel variants in this folder:

| Variant | Flag | What is replicated / sharded |
| - | - | - |
| Classic DDP | default | Params and optimizer state replicated on every DP rank. Gradients all-reduced. |
| Distributed optimizer | `--use-distributed-optimizer` | Optimizer state sharded over DP. Gradients reduce-scattered into shards; params all-gathered before use. |
| Megatron FSDP | `--use-megatron-fsdp` | Params, gradients and optimizer state sharded (ZeRO-3 style). `fsdp/src/megatron_fsdp/`. |
| Torch FSDP2 | `--use-torch-fsdp2` | PyTorch's native FSDP2 (`torch_fully_sharded_data_parallel.py`). |

## File map

| Path | What it is |
| - | - |
| `distributed_data_parallel.py` (950 lines) | `DistributedDataParallel`: hooks, param sync, grad sync, no_sync, broadcast, buffer offload. |
| `param_and_grad_buffer.py` (2122 lines) | `_ParamAndGradBuffer`, `_ParamAndGradBucket`, `_ParamAndGradBucketGroup`: the flat buffers and their communication methods. |
| `finalize_model_grads.py` | The end-of-step reductions: DP grads, sequence-parallel LayerNorm grads, embedding grads across pipeline stages, router grads. |
| `distributed_data_parallel_config.py` | `DistributedDataParallelConfig`: every DDP knob. |
| `data_parallel_base.py` | `_BaseDataParallel`: the shared wrapper base. |
| `fsdp/src/megatron_fsdp/` | Megatron FSDP: sharding, uneven DTensors, mixed precision, param buffers. |
| `torch_fully_sharded_data_parallel.py` | The adapter for PyTorch FSDP2. |
| `param_gather.py` | Helpers for all-gathering parameters. |
| `reduce_scatter_with_fp32_accumulation.py` | A reduce-scatter that sends low precision and accumulates in FP32. |

## How it works, step by step

### 1. Flat buffers instead of per-parameter gradients

`_ParamAndGradBuffer` (`param_and_grad_buffer.py:1063`) takes all parameters of one dtype in a model chunk and copies them into one contiguous tensor `param_data`. Gradients go into a matching `grad_data` tensor. The buffer is then cut into buckets of roughly `bucket_size` parameters (`_ParamAndGradBucket`).

Why: one big collective per bucket is much faster than one small collective per parameter, and a flat gradient tensor is ready for fused optimizer kernels.

The default bucket size is `max(40_000_000, 1_000_000 * dp_size)` parameters (`distributed_data_parallel.py:172`). The comment explains: at large DP sizes, the per-rank chunk of a collective must stay big enough to be bandwidth-bound and not latency-bound.

### 2. Backward hooks and asynchronous reduction

Each parameter gets a backward hook. When its gradient is ready, `register_grad_ready()` marks it in the bucket. When every parameter of a bucket has arrived, the bucket group starts its collective:
- Plain DDP: `all_reduce` over the DP group.
- Distributed optimizer: `reduce_scatter`, so each DP rank ends up with one shard.

The collective is asynchronous. The backward pass of the next layers runs while it is in flight. `no_sync()` disables this reduction for the micro-batches that are not the last one, because gradients accumulate locally first. The pipeline schedule calls it (section 04).

If `gradient_accumulation_fusion` is on (section 03), the weight gradient is accumulated directly into `main_grad` by the GEMM, so no separate add is needed.

### 3. The distributed optimizer

With `--use-distributed-optimizer`, the optimizer state is split over the DP ranks. Each rank owns `1/DP` of the parameters (by flat-buffer offset) and their Adam moments. The flow per step:

1. Backward: reduce-scatter gradients. Each rank now has the full gradient of its own shard.
2. Optimizer step on the shard only.
3. Before the next forward: all-gather the updated parameters, so every rank has the full weights again.

`overlap_param_gather` starts that all-gather early, bucket by bucket, and hides it behind the forward compute. The forward pre-hook (`enable_forward_pre_hook` / `_make_forward_pre_hook`) waits for the bucket that is about to be used.

The distributed optimizer code itself is in `megatron/core/optimizer/distrib_optimizer.py` (section 10), but the buffers and collectives it uses live here.

### 4. Megatron FSDP and Torch FSDP2

Megatron FSDP (`fsdp/src/megatron_fsdp/`) shards parameters too, not only optimizer state. Its sharding strategy enum is the ZeRO ladder `("no_shard", "optim", "optim_grads", "optim_grads_params")` (`distributed_data_parallel_config.py:13`). FSDP2 is PyTorch's version, adapted in `torch_fully_sharded_data_parallel.py`. The README gives the required flag combinations:

```
# Megatron-FSDP
--use-megatron-fsdp --ckpt-format fsdp_dtensor --init-model-with-meta-device
# FSDP2
--use-torch-fsdp2 --no-gradient-accumulation-fusion --ckpt-format torch_dist
```

### 5. finalize_model_grads()

Some gradients need reductions that DDP does not do. `finalize_model_grads()` (`finalize_model_grads.py:721`) runs after the schedule drains the pipeline:

1. `model_chunk.finish_grad_sync()`: wait for the DP reduce-scatter or all-reduce.
2. Conditional embedder grads across PP (DiT models).
3. Router gradients (`_allreduce_router_grads`) when needed.
4. Non-tensor-parallel grads across TP, for example LayerNorm (sequence parallel). These are replicated on every TP rank, so their grads must be summed.
5. Replicated grads across the GTP_remat axis.
6. Word and position embedding grads across first and last pipeline stages (`_allreduce_word_embedding_grads`), because tied embeddings live on two stages.
7. Optional per-token scaling of gradients.

### 6. Memory offload

`_ParamAndGradBuffer.offload_to_cpu()` and `reload_from_cpu()` move parameters and gradients to the host. `DistributedDataParallel.offload_grad_buffers()` / `restore_grad_buffers()` wrap it. This trades PCIe time for GPU memory.

### 7. The DDP config, field by field

`DistributedDataParallelConfig` (`distributed_data_parallel_config.py:17`) is where the policy lives:

| Field | Default | What it changes |
| - | - | - |
| `use_distributed_optimizer` | False | Reduce-scatter instead of all-reduce, and shard optimizer state (§10). |
| `num_distributed_optimizer_instances` | 1 | Partial DistOpt: shard the DP domain into this many independent optimizer replicas. |
| `overlap_grad_reduce` | False | Start the gradient collective during backward, not after it. |
| `overlap_param_gather` | False | Start the next layer's param all-gather during the forward. |
| `align_param_gather` | False | All PP stages launch their param all-gathers together. |
| `param_gather_in_forward_order` | False | Dispatch bucket groups in forward order, so the first layer is gathered first. |
| `bucket_size` / `num_buckets` | None | Communication granularity. The default is `max(40_000_000, 1_000_000 * dp_size)` parameters per bucket, so large DP jobs do not become latency-bound. |
| `pad_buckets_for_high_nccl_busbw` | False | Pad each bucket to a multiple of 2^16 elements, because NCCL reaches high bus bandwidth when the message size is a large power of two. |
| `grad_reduce_in_fp32` | False | Accumulate and reduce gradients in fp32. |
| `reduce_scatter_with_fp32_accumulation` | False | Send low precision over the wire, accumulate in fp32 locally. |
| `average_in_collective` | False | Divide by the DP size inside the collective instead of afterwards. |
| `check_for_nan_in_grad`, `check_for_large_grads` | False | Inspect the bucket before communicating; a bad value can abort the step early. |
| `shard_embedding_grad_allreduce` | False | The tied-embedding gradient all-reduce only covers the DistOpt shard, which is about `1/DP` of the bytes. |
| `grad_buffer_offload`, `fsdp_double_buffer` | False | Offload the gradient buffer, or double-buffer FSDP gathers. |

### 8. Buckets and the reduce path

A bucket is the unit of communication. `_ParamAndGradBuffer` (`param_and_grad_buffer.py:1063`) holds one flat parameter tensor and one flat gradient tensor for a whole buffer, and cuts them into `_ParamAndGradBucket`s whose `param_data` and `grad_data` are views into the flat tensors. `_ParamAndGradBucketGroup` (`:253`) does the collectives for all buckets that share the same process groups.

The backward flow:

1. Each parameter gets `main_grad`, a view into the bucket's `grad_data`.
2. A backward hook (`register_grad_ready`, `:910`) marks the parameter's gradient as ready.
3. When every parameter in a bucket is ready, `start_grad_sync()` (`:655`) launches the reduce-scatter (DistOpt) or all-reduce (plain DDP) for that bucket.
4. `finish_grad_sync()` (`:830`) waits for the outstanding collectives.

With `overlap_grad_reduce`, the launch happens as soon as a bucket is full, so the network works while the next layers compute. With `overlap_param_gather`, the reverse happens in the forward: the all-gather for layer `k+1` starts while layer `k` runs.

Two details make the buffers fast:

- The gradient tensor can be laid out as optimizer shards (the DistOpt layout), so the reduce-scatter writes directly where the optimizer will read.
- The buffers understand quantized tensors (MXFP8, NVFP4). `_compute_nvfp4_packed_layout()` (`:1595`) packs them, and `_register_nccl_mem_pool()` registers the buffer with NCCL so collectives use it without a copy.

### 9. Three data-parallel implementations

The same DP group can be used in three ways, chosen by flags:

| Implementation | Flag | What is sharded | Checkpoint format |
| - | - | - | - |
| Megatron DDP (+ optional DistOpt) | default | Nothing, or optimizer state with DistOpt | `torch_dist` |
| Megatron-FSDP | `--use-megatron-fsdp` | Gradients and/or parameters and optimizer state, over one or two DP axes | `fsdp_dtensor` |
| Torch FSDP2 | `--use-torch-fsdp2` | Parameters and gradients through PyTorch FSDP2 | `torch_dist` |

Megatron-FSDP is a hybrid: `data_parallel_sharding_strategy` takes one value from the ZeRO ladder `no_shard`, `optim`, `optim_grads`, `optim_grads_params`, and `outer_dp_sharding_strategy` does the same for the outer DP axis. That gives HSDP-style sharding: replicate over one axis, shard over the other. It also has its own knobs for main-parameter and gradient dtypes (`megatron_fsdp_main_params_dtype`, `megatron_fsdp_grad_comm_dtype`), fine-grained gather, double buffering and CUDA graph mode. `distributed/fsdp/` holds the adapters (`mcore_adapter_v1.py`, `mcore_adapter_v2.py`, `fsdp_unit_collector.py`) that map Megatron modules onto FSDP units.

Torch FSDP2 is the PyTorch path: it requires `--no-gradient-accumulation-fusion` and `torch_dist` checkpoints. `torch_fully_sharded_data_parallel.py` is the wrapper. The README lists the exact flag sets for both.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `DistributedDataParallel` | `distributed_data_parallel.py:88` | `ddp_config`, `dp_group`, `dp_cp_group`, `intra_dp_cp_group`, `expt_dp_group`, `tp_group`, `pp_group`, `ep_group`, `bucket_size`, `force_all_reduce`, `param_to_bucket_group`. |
| `_ParamAndGradBuffer` | `param_and_grad_buffer.py:1063` | `data_parallel_group`, `param_data`, `grad_data`, `buckets`, `bucket_groups`, `numel`, `shard_range`. |
| `_ParamAndGradBucket` | `param_and_grad_buffer.py:107` | `params`, `param_data`, `grad_data`, `offset`, `numel_unpadded`, `gradient_scaling_factor`, `bucket_id`, `param_to_index`, `layerwise_params_list`. |
| `_ParamAndGradBucketGroup` | `param_and_grad_buffer.py:253` | `buckets`, `tp_group`, `dp_group`, `dp_cp_group`, `overlap_grad_reduce`, `overlap_param_gather`, `grad_reduce_in_fp32`; `start_grad_sync()`, `finish_grad_sync()`, `start_param_sync()`, `finish_param_sync()`. |
| `DistributedDataParallelConfig` | `distributed_data_parallel_config.py` | `grad_reduce_in_fp32`, `overlap_grad_reduce`, `overlap_param_gather`, `align_param_gather`, `use_distributed_optimizer`, `num_distributed_optimizer_instances`, `bucket_size`, `num_buckets`, `average_in_collective`, `check_for_nan_in_grad`. |

## Pseudocode

Simplified backward-and-reduce flow:

```python
# backward hook for each param
def grad_ready(param):
    bucket = param_to_bucket[param]
    bucket.ready_count += 1
    if bucket.ready_count == len(bucket.params):
        group = bucket.bucket_group
        if group.ddp_config.use_distributed_optimizer:
            # each DP rank keeps one shard of the flat gradient
            handle = reduce_scatter_async(bucket.grad_data, group.dp_group)
        else:
            handle = all_reduce_async(bucket.grad_data, group.dp_group)
        bucket.comm_handle = handle     # not waited yet

# after the pipeline schedule
def finalize_model_grads(model, pg_collection):
    for chunk in model:
        chunk.finish_grad_sync()        # wait for all bucket collectives
    allreduce_non_tp_grads(model, tp_group)      # LayerNorm, sequence parallel
    allreduce_embedding_grads(model, embd_group) # tied embeddings across PP stages

# optimizer step (distributed optimizer)
optimizer.step()                       # only on this rank's shard
for bucket in buckets:
    all_gather_async(bucket.param_data, dp_group)   # refill full params
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--use-distributed-optimizer` | `DistributedDataParallelConfig.use_distributed_optimizer` | Shard optimizer state over DP with reduce-scatter. |
| `--overlap-grad-reduce` | `overlap_grad_reduce` | Overlap gradient reduction with backward. |
| `--overlap-param-gather` | `overlap_param_gather` | Overlap parameter all-gather with forward. |
| `--ddp-bucket-size`, `--ddp-num-buckets` | `bucket_size`, `num_buckets` | Communication granularity. |
| `--grad-reduce-in-fp32` | `grad_reduce_in_fp32` | Accumulate gradients in FP32 for the reduction. |
| `--ddp-average-in-collective` | `average_in_collective` | Average inside the collective instead of after it. |
| `--ddp-reduce-scatter-with-fp32-accumulation` | `reduce_scatter_with_fp32_accumulation` | Send low precision, accumulate FP32. |
| `--check-for-nan-in-grad` | `check_for_nan_in_grad` | NaN check before communication. |
| `--use-megatron-fsdp` | FSDP adapter | Shard parameters with Megatron FSDP. |
| `--use-torch-fsdp2` | FSDP adapter | Shard parameters with PyTorch FSDP2. |
| `--fp8-param-gather` | `fp8_param_gather` | Keep gathered parameters in FP8. |

## How it connects

- **Gets from §02:** the `dp`, `dp_cp`, `expt_dp`, `tp`, `pp` and `embd` groups.
- **Gets from §04:** the schedule calls `no_sync()` and `start_grad_sync()` at the right times.
- **Gets from §03:** `main_grad` and the fused weight-gradient kernels.
- **Gives to §10:** reduced gradients and, with the distributed optimizer, the per-rank parameter shards the optimizer updates.
- **Gives to §12:** the FSDP/DTensor path has its own checkpoint formats (`fsdp_dtensor`, `torch_dist`).

## Not confirmed

- I did not run FSDP or the distributed optimizer. Their descriptions come from the code, the class docstrings and the README in this folder.
- The exact bucket-to-group assignment algorithm (`_ParamAndGradBuffer._new_bucket`, `new_group`) has many special cases (expert buffers, layer-wise optimizer, MXFP8). I read the main path, not all of them.
