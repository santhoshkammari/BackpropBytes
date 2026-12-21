# 03. Tensor parallelism: splitting one layer across GPUs

> Scope: `megatron/core/tensor_parallel/` (all files), plus the TP parts of `megatron/core/transformer/attention.py`, `mlp.py` and `extensions/transformer_engine.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart LR
    X["x: full activation"] --> C["ColumnParallelLinear: A split by columns"]
    C --> Y["y_i = x A_i: one shard per rank"]
    Y --> G["optional all-gather"]
    Y --> R["RowParallelLinear: B split by rows"]
    R --> Z["z_i = y_i B_i"]
    Z --> AR["all-reduce over TP"]
    AR --> O["z: full activation"]
```

A tensor-parallel (TP) layer cuts one weight matrix over several GPUs. Each GPU keeps one slice and computes a partial result. Two layer types are enough to build a whole transformer:
- **Column parallel:** the output dimension is cut. Each rank produces a different slice of the output, and no communication is needed.
- **Row parallel:** the input dimension is cut. Each rank multiplies its input slice by its weight slice, and the partial sums are added with one all-reduce.

A two-layer MLP (`A` then `B`) becomes one column layer followed by one row layer. That is one all-reduce per MLP, in the forward pass, and one in the backward pass.

## What this part does

**Inputs:** a full activation tensor (or one already split), a weight shard, and the TP process group.

**Outputs:** the correct partial or full activation, and gradients that are reduced over the TP group exactly once.

Why it exists: a single layer of a large model can be too big for one GPU's memory, or too slow. TP makes every GPU hold `1/TP` of the weights of a layer, and lets all of them work on the same micro-batch. This is different from data parallelism, where every GPU has the full model and works on different data.

The cost is communication. A column layer needs none in the forward pass. A row layer needs an all-reduce. With sequence parallelism the all-reduce becomes a reduce-scatter, and the matching gather is fused into the next column layer.

## File map

| Path | What it is |
| - | - |
| `layers.py` (1802 lines) | `ColumnParallelLinear`, `RowParallelLinear`, `VocabParallelEmbedding`, the fused linear autograd function, and weight init helpers. |
| `mappings.py` (750 lines) | The autograd functions that move tensors between TP regions: reduce, scatter/gather, all-gather, reduce-scatter, all-to-all, and the sequence-parallel versions. |
| `random.py` (652 lines) | The CUDA RNG tracker. One stream per TP rank, so dropout is different on each rank and identical across data-parallel replicas. |
| `cross_entropy.py` | Vocab-parallel cross entropy entry. |
| `data.py` | Helpers to scatter data across the TP group. |
| `utils.py` | `split_tensor_along_last_dim`, `divide`, and other small helpers. |
| `generalized_tensor_parallelism.py` (3694 lines) | GTP: weight sharding with per-weight all-gather ("rematerialization"). |
| `gtp_*.py` | GTP support: CUDA graphs, checkpointing, symmetric memory, layout, API. |
| `inference_layers.py` | TP-aware layers used by inference. |
| `extensions/transformer_engine.py` | `TELinear`, `TEColumnParallelLinear`, `TERowParallelLinear`: the Transformer Engine versions used by the default specs. |

## How it works, step by step

### 1. Column-parallel linear

`ColumnParallelLinear.__init__` (`layers.py:1089`) does:

```python
world_size = get_pg_size(self.tp_group)
self.output_size_per_partition = divide(output_size, world_size)
self.weight = Parameter(torch.empty(self.output_size_per_partition, self.input_size, ...))
```

The weight is `[out/TP, in]`. The forward pass is a plain matmul with no communication. If `gather_output=True`, it all-gathers the output at the end. In a transformer MLP, `gather_output` is usually false, because the next layer is row parallel and wants the split input.

### 2. Row-parallel linear

`RowParallelLinear.__init__` (`layers.py:1513`):

```python
self.input_size_per_partition = divide(input_size, world_size)
self.weight = Parameter(torch.empty(self.output_size, self.input_size_per_partition, ...))
if self.sequence_parallel and not self.input_is_parallel:
    raise RuntimeError("To enable `sequence_parallel`, `input_is_parallel` must be `True`")
```

The weight is `[out, in/TP]`. The forward pass computes the local matmul, then reduces the partial sums over the TP group. The bias is added after the reduction on one rank (or with the bias skipped and added by the caller).

### 3. The fused linear autograd function

`LinearWithGradAccumulationAndAsyncCommunication` (`layers.py:751`) is the engine under both layer types. In the forward pass it:
1. If sequence parallel, all-gathers the input along the first dimension into a preallocated buffer (`get_global_memory_buffer()`).
2. Runs the GEMM.

In the backward pass it computes `grad_input = grad_output @ weight`, then:
- If `allreduce_dgrad`, starts an **async** all-reduce of `grad_input` and computes the weight gradient while it runs. This is the overlap that keeps TP from stalling the GPU.
- If sequence parallel, starts an async **reduce-scatter** instead of the all-reduce.
- If `gradient_accumulation_fusion`, accumulates the weight gradient directly into `weight.main_grad` with a fused kernel (`wgrad_gemm_accum_fp32` or `wgrad_gemm_accum_fp16`).

The code comment explains the ordering assumption: with `CUDA_DEVICE_MAX_CONNECTIONS=1`, the all-gather is scheduled before the gradient computation.

### 4. Sequence parallelism

Plain TP still replicates the activations between the row and column layers (LayerNorm, dropout, residual). Sequence parallelism (SP) splits those activations along the sequence dimension too. In `mappings.py`:
- `_ScatterToSequenceParallelRegion`: forward splits along the first dim, backward gathers.
- `_GatherFromSequenceParallelRegion`: forward all-gathers, backward reduce-scatters.
- `_ReduceScatterToSequenceParallelRegion`: forward reduce-scatters, backward all-gathers.

So the activation between layers is `[seq/TP, batch, hidden]` instead of `[seq, batch, hidden]`. This needs `sequence_parallel=True` in the config and `input_is_parallel=True` on the row layer.

### 5. Vocab-parallel embedding and cross entropy

`VocabParallelEmbedding` (`layers.py:349`) splits the vocabulary over the TP ranks. Each rank owns a slice of the embedding table, and only the ranks that own a token id produce its embedding; the others produce zeros, and one all-reduce sums them.

For the loss, the logits are split over the vocabulary too. The vocab-parallel cross entropy computes the local max and sum of exponentials, all-reduces those two scalars (not the full logits), and then computes the local loss. This keeps the large logit tensor distributed.

### 6. The RNG tracker

With TP, each rank holds a different shard of the weights. Weight initialization must use the same seed for the whole shard (so the pieces fit together), but dropout must be different on each rank (each rank holds different tokens). `random.py` implements `ModelParallelRNGTracker`, with separate streams for model parallel, expert parallel, data parallel, and the GTP axes. `_set_random_seed()` in `initialize.py` installs it at startup.

### 7. Generalized tensor parallelism (GTP)

`generalized_tensor_parallelism.py` adds an axis that shards weights along `out_features` across `gtp_remat_size` ranks and all-gathers each weight just before its GEMM, on every forward and backward pass. The name "remat" means weight rematerialization, not activation recomputation. The code says this explicitly in `initialize_model_parallel`'s docstring. It lets a weight-heavy model fit by trading memory for communication.

### 8. Inside the autograd function every linear uses

`ColumnParallelLinear` and `RowParallelLinear` both call `linear_with_grad_accumulation_and_async_allreduce()`, which wraps `LinearWithGradAccumulationAndAsyncCommunication` (`layers.py:751`). It combines four jobs in one autograd function:

- **Gradient accumulation fusion.** When `gradient_accumulation_fusion` is on and the weight has a `main_grad` buffer, the weight GEMM writes straight into `main_grad` instead of producing a separate `weight.grad`. No `[p] += dp` pass is needed (§05).
- **Sequence-parallel gather.** In the forward, if `sequence_parallel`, the input `[s/tp, b, h]` is all-gathered into a preallocated buffer from `get_global_memory_buffer()` before the GEMM. In the backward, the gradient is reduce-scattered back to `[s/tp, b, h]`.
- **Async dgrad all-reduce.** For a row-parallel layer, the gradient with respect to the input must be summed over TP. The function starts the all-reduce (or reduce-scatter) on a side stream and returns a handle, so the next layer's GEMM can run meanwhile. `allreduce_dgrad` controls whether it does this.
- **Deferred weight gradients.** With `grad_output_buffer` and `wgrad_deferral_limit`, the backward can stash the gradient output and compute the weight gradient later. This is used for the final embedding layer, whose weight GEMM is postponed until the pipeline has finished the other work.

The backward also casts `grad_output` back to the input dtype, and re-gathers the weight for GTP (`all_gather_and_prefetch_bwd()`), because the weight shard was all-gathered in the forward and released again.

### 9. Parameters and initialization

A TP weight is not just a tensor. `set_tensor_model_parallel_attributes(tensor, is_parallel, dim, stride)` tags it with:

| Attribute | Meaning |
| - | - |
| `tensor_model_parallel` | True if the parameter is split over TP. |
| `partition_dim` | The dimension that is split (0 for column-parallel output, 0 for embedding rows, 1 for row-parallel input). |
| `partition_stride` | The stride inside that dimension (for strided shards). |

`param_is_not_tensor_parallel_duplicate()` uses those tags: for a TP-sharded parameter only rank 0 of the TP group is the "owner" for checkpoint saving and for optimizer decisions. The other ranks hold markers, not duplicates.

Initialization has two paths. `_initialize_affine_weight_gpu()` initializes directly on the GPU with `init_method`, and `_initialize_affine_weight_cpu()` builds the full weight on CPU, splits it, then copies the shard to the GPU. The CPU path can keep a master weight for tests. `use_cpu_initialization` selects between them, and `perform_initialization=False` skips it (the weight will be loaded from a checkpoint).

### 10. Vocab-parallel embedding and cross entropy

The vocabulary is the largest dimension in a language model, so it is also split over TP:

- `VocabParallelEmbedding` (`layers.py:349`) owns rows `[vocab_start, vocab_end)` of the embedding table. A token id outside that window is masked out on this rank; the forward then all-reduces the partial embeddings, because exactly one rank holds each token's row. With `reduce_scatter_embeddings`, it reduce-scatters instead, which fuses the sum with the sequence-parallel split.
- `VocabParallelCrossEntropy` (`core/ops/loss/cross_entropy.py`) computes the loss without ever materializing the full logits. Each rank computes the max over its vocab shard, then an all-reduce MAX gives the global max. Each rank exponentiates and sums its shard, and an all-reduce SUM gives the denominator. The target logit is read only on the rank that owns the target id (`target_mask`). The loss is `log(sum) + max - logit[target]`.
- The fused variants (`fused_cross_entropy.py`, `liger_cross_entropy.py`, `vocab_sum.py`) do the same math in custom kernels, with a batch-invariant mode when determinism is required.

This is why the LM head is a column-parallel layer: its output shard feeds the vocab-parallel loss directly.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `ColumnParallelLinear` | `layers.py:1089` | `input_size`, `output_size`, `output_size_per_partition`, `weight`, `bias`, `gather_output`, `tp_group`, `sequence_parallel`. |
| `RowParallelLinear` | `layers.py:1513` | `input_size`, `output_size`, `input_size_per_partition`, `weight`, `bias`, `input_is_parallel`, `sequence_parallel`, `tp_group`. |
| `VocabParallelEmbedding` | `layers.py:349` | `num_embeddings`, `embedding_dim`, `vocab_start_index`, `vocab_end_index`, `weight`. |
| `LinearWithGradAccumulationAndAsyncCommunication` | `layers.py:751` | Saved `input`, `weight`, `main_grad`, flags `sequence_parallel`, `allreduce_dgrad`, `gradient_accumulation_fusion`. |
| `ModelParallelRNGTracker` | `random.py` | Per-device generator states for each RNG stream. |

## Pseudocode

Simplified column + row MLP with sequence parallelism:

```python
# ColumnParallelLinear.forward (y = x A), A is [out/TP, in]
x = gather_from_sequence_parallel_region(x) if sequence_parallel else x
y = x @ A_local.t() + b_local          # no communication
# ... activation (GeLU) on y ...

# RowParallelLinear.forward (z = y B), B is [out, in/TP]
z_local = y @ B_local.t()             # each rank has a partial sum
z = all_reduce(z_local, group=tp)     # forward: sum the partials
# with sequence parallel the backward of the gather does reduce-scatter instead

# backward, inside LinearWithGradAccumulationAndAsyncCommunication:
gx = gy @ W
handle = all_reduce(gx, group=tp, async_op=True)   # overlap ...
gW = gy.t() @ x                                    # ... with this GEMM
main_grad += gW                                   # fused accumulation
handle.wait()
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--tensor-model-parallel-size` | `TransformerConfig.tensor_model_parallel_size` | Number of TP ranks. |
| `--sequence-parallel` | `TransformerConfig.sequence_parallel` | Split activations along the sequence too. |
| `--tp-comm-overlap` | `TransformerConfig.tp_comm_overlap` | Overlap TP communication with GEMMs (uses Transformer Engine buffers). |
| `--gradient-accumulation-fusion` | `TransformerConfig.gradient_accumulation_fusion` | Accumulate weight gradients into `main_grad` with a fused kernel. |
| `--defer-embedding-wgrad-compute` | `TransformerConfig.defer_embedding_wgrad_compute` | Compute the embedding weight gradient later, to hide it. |
| `--gtp-weight-remat-size` | `TransformerConfig.gtp_weight_remat_size` | GTP weight sharding factor. |

## How it connects

- **Gets from §02:** the `tp` and `tp_cp` process groups.
- **Gives to §07:** the linear layers and their TP behavior. The attention QKV projection and output projection are built from the layer spec; with Transformer Engine they are `TEColumnParallelLinear` and `TERowParallelLinear`, which are TE versions of the same split (`extensions/transformer_engine.py:2147`, `:2431`).
- **Gives to §04:** TP groups are the unit that pipeline stages are built from: a pipeline stage is a set of TP ranks.
- **Gives to §09:** MoE experts can use a different TP degree (`expert_tensor_parallel_size`).
- **Gives to §10:** the optimizer sees TP-sharded parameters, so its state is sharded the same way.

## Not confirmed

- I did not run a multi-GPU job. The communication pattern is read from the code, not measured.
- The exact interaction of the Transformer Engine linear with Megatron's fused autograd function depends on the installed TE version. The file has version checks (`is_te_min_version`); I did not follow every branch.
