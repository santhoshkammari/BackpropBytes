# 15. Kernels, models and memory: the low-level layer

> Scope: `trl/kernels/`, `trl/models/`, `trl/extras/profiling.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    subgraph K["trl/kernels: math without the big tensors"]
        CL["ChunkedLogProbFunction: per-token log-probs + entropy, tiled over the vocab"]
        CD["ChunkedDivergenceFunction: student/teacher JSD, tiled"]
        LE["selective_log_softmax_and_entropy (Triton)"]
        TP["TreePaths: tree attention metadata"]
        TF["tree_flex_attention: block mask via FlexAttention"]
        TI["tree_indexed_attention"]
        SA["SparseAttention: Triton indexed attention"]
        TM["TreeSSD / TreeMamba2Mixer"]
        TG["TreeConv1d / TreeGatedDeltaRule"]
    end
    subgraph M["trl/models: fit on the GPU"]
        AO["activation offloading: saved tensors to CPU"]
        SAC["selective activation checkpointing: save attention, recompute the rest"]
        UT["prepare_deepspeed, prepare_fsdp, unwrap_model_for_generation"]
    end
    subgraph P["trl/extras"]
        PR["ProfilingContext: time blocks, log to wandb / mlflow / trackio"]
    end
    K --> TR["all trainers"]
    M --> TR
    P --> TR
```

This is the part of TRL that is not about algorithms: the custom autograd functions that keep the vocabulary-sized tensors out of memory, the tree-attention kernels that make async packing possible, and the memory machinery (offloading, selective checkpointing) that decides whether a training run fits.

## What this part does

- `trl/kernels/`: Triton and PyTorch autograd functions for the fused LM head (`chunked_logprob`), the distillation divergence (`chunked_divergence`), the tree attention family (`tree_paths`, `tree_flex_attention`, `tree_indexed_attention`, `tree_mamba2`, `tree_gated_delta_rule`), plus `sparse_attention` and `logprob_entropy`.
- `trl/models/`: activation offloading, selective activation checkpointing, and the distributed preparation/unwrapping helpers.
- `trl/extras/profiling.py`: timing contexts that log to the configured trackers.

Input: hidden states, head weights, attention metadata, a model. Output: log-probs and divergences with bounded memory, faster attention, a smaller memory footprint, and timings.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/kernels/chunked_logprob.py` | 772 | `ChunkedLogProbFunction`: fused LM head, optional entropy / mean logit / top-1 flag, support and score ids. |
| `trl/kernels/chunked_divergence.py` | 909 | `ChunkedDivergenceFunction`: generalized JSD between two models, student gradient only. |
| `trl/kernels/logprob_entropy.py` | 276 | `_LogProbEntropyFunction`, `selective_log_softmax_and_entropy` (Triton). |
| `trl/kernels/sparse_attention.py` | 187 | `SparseAttention`: Triton attention over per-query key indices. |
| `trl/kernels/tree_paths.py` | 47 | `tree_path_sources`, `tree_reach`: path metadata of a packed tree row. |
| `trl/kernels/tree_flex_attention.py` | 83 | Block-mask construction for tree attention with FlexAttention. |
| `trl/kernels/tree_indexed_attention.py` | 163 | `TreePaths`: cached paths and block masks per sliding window. |
| `trl/kernels/tree_mamba2.py` | 490 | `TreeSSD`, `TreeMamba2Mixer`: tree-aware state-space layers. |
| `trl/kernels/tree_gated_delta_rule.py` | 2,118 | `TreeConv1d`, `TreeGatedDeltaRule`: tree-aware linear attention. |
| `trl/models/activation_offloading.py` | 752 | `get_act_offloading_ctx_manager`, pinned-memory offload of saved tensors. |
| `trl/models/selective_activation_checkpointing.py` | 121 | `enable_selective_activation_checkpointing`. |
| `trl/models/utils.py` | 422 | `prepare_deepspeed`, `prepare_fsdp`, `unwrap_model_for_generation`, `disable_gradient_checkpointing`. |
| `trl/extras/profiling.py` | 226 | `ProfilingContext`, `profiling_context`, `profiling_decorator`. |

## How it works, step by step

### 1. The fused LM head, without `[N, V]` logits

`ChunkedLogProbFunction.forward(hidden, weight, bias, targets, temperature, chunk_size, ...)`:

- the projection `hidden @ weight.T` runs in cuBLAS on `[TOKEN_CHUNK_SIZE, chunk_size]` tiles;
- a Triton kernel folds each tile into online-logsumexp statistics in one pass (`running_max`, `sum_exp`, ...);
- it returns the per-token log-prob of the target, optionally the entropy, the mean logit, and whether the target is the argmax;
- the backward pass recomputes each tile, turns it into the logits gradient in place, and accumulates the gradient GEMMs in fp32.

Two subtleties:

- **Target-excluding normalization** (paper 2610.31642): the normalization excludes one maximum before the logsumexp, so the loss and target gradient stay accurate at high confidence.
- **Support ids**: an `[N, K]` tensor of candidate token ids (padded with -1). When given, the log-probs and their gradient are normalized over each row's support (the set the sampler could draw from) instead of the whole vocabulary, matching a sampler that drew from a top-k/top-p truncated distribution. The entropy stays full-vocabulary. **Score ids** return the log-prob of each of those tokens under the same normalization, differentiably.

`vocab_size` scores only the first rows of a padded head.

```mermaid
flowchart TD
    H["hidden states [N, H] + head weight [V, H]"] --> TILE["for each vocab tile: hidden @ tile.T"]
    TILE --> LSE["online logsumexp: running max and sum_exp"]
    LSE --> LP["target log-prob = target logit - logsumexp"]
    LP --> OUT["log_probs, optional entropy, mean logit, is_top1"]
    OUT --> BW["backward: recompute each tile, turn it into the logits gradient in place"]
    BW --> ACC["accumulate the gradient GEMMs in fp32"]
```

This function is what backs `fused_lm_head=True` in every trainer, and the `support_ids` argument is what lets vLLM's truncated sampling be corrected exactly (§07, §11).

### 2. The chunked divergence

`ChunkedDivergenceFunction.forward(student_hidden, student_weight, student_bias, teacher_hidden, teacher_weight, teacher_bias, beta, temperature, ...)`:

- computes the per-token divergence between the student and teacher next-token distributions, plus the student entropy, without materializing either `[N, V]` logits;
- `beta` selects forward KL (0), reverse KL (1) or the generalized JSD with mixture `(1-beta) p_student + beta p_teacher`;
- the gradient flows to the student only; the entropy has none;
- it uses the same target-excluding normalization idea, a second pass that centers student-teacher logit differences, and `log1p`/`expm1` to keep small gradients near teacher agreement;
- the tile buffers (`s_buf`, `t_buf`) are reused across chunks.

This is the kernel behind §12's distillation loss.

### 3. Tree attention

A packed row is a trie: several sequences share prefixes. Plain causal attention would let one sequence see another's tokens. The tree kernels give each token only its own root-to-node path:

- `tree_paths.tree_path_sources(cu_q, parents, n_tokens, width)` returns, for each token, the token `k` steps back on its own path (`-1` past the root);
- `TreePaths.sources(width)` caches that tensor;
- `TreePaths.block_mask(sliding_window)` builds a FlexAttention block mask once per window and shares it across layers: `kv_idx <= q_idx` and `q_idx < reach[kv_idx]`, plus the optional sliding window;
- `tree_indexed_attention` and `sparse_attention` are the indexed-attention implementations (each query gets a list of key positions);
- `tree_mamba2` and `tree_gated_delta_rule` do the same for linear-attention layers, where the recurrent state must follow the tree paths rather than a flat sequence.

`SparseAttention` is a Triton autograd function: it tiles the keys by available shared memory (from 228 KiB on H100 down to 64 KiB on MI300), pads the index list to whole tiles so loads stay unmasked, and uses `ieee` math for fp32 (Triton's default TF32 is off by ~1e-3).

### 4. Memory: offloading and selective checkpointing

- **Activation offloading** (`get_act_offloading_ctx_manager`): a `saved_tensors_hooks` context that moves saved activations to CPU pinned memory during the forward and brings them back during the backward. Deriving from torchtune's implementation, it handles FSDP2 DTensors and deduplicates tensors sharing storage.
- **Selective activation checkpointing** (`enable_selective_activation_checkpointing`): wraps the model's checkpoint-enable method with a policy-based SAC context. The policy saves attention ops (`MUST_SAVE`) and recomputes everything else (`PREFER_RECOMPUTE`). Attention backward is irreducible, but its recompute is not; saving the attention output costs one hidden-state-sized tensor per layer and recovers most of the checkpointing slowdown. It forces non-reentrant checkpointing, which SAC requires, and is idempotent.

### 5. Distributed helpers

- `prepare_deepspeed(model, accelerator)`: wraps a model with DeepSpeed and returns the engine plus the optimizer/scheduler info.
- `prepare_fsdp(model, accelerator)`: FSDP2 preparation, with mixed-precision handling.
- `unwrap_model_for_generation(model, accelerator, generation_kwargs=None, ...)`: a context manager that unwraps DDP/FSDP/DeepSpeed (optionally gathering ZeRO-3 params), temporarily patches the generation config, and restores everything after generation.

### 6. Profiling

`ProfilingContext(name, report_to, is_main_process, step)` times a block and logs `profiling/Time taken/<name>` to Weights & Biases, MLflow or Trackio. `profiling_context(trainer, name)` adapts it to a trainer instance, and `profiling_decorator` wraps a method. The GRPO trainer uses it around generation, rewards and the vLLM calls.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `ChunkedLogProbFunction` | `chunked_logprob.py` | `hidden [N, H]`, `weight [V, H]`, `bias [V]`, `targets [N]`, `temperature`, `chunk_size`, `support_ids [N, K]`, `score_ids [N, K]`, `vocab_size` |
| `ChunkedDivergenceFunction` | `chunked_divergence.py` | student/teacher hidden states, head weights and biases, `beta`, `temperature`, logit scales, softcaps, `vocab_size` |
| `TreePaths` | `tree_indexed_attention.py` | `cu_q`, `parents`, `depths`, `cu_k`, `n_tokens`, cached `_sources`, `_groups`, `_block_masks` |
| offloading manager | `activation_offloading.py` | storage map, pinned memory, DTensor hooks |
| `ProfilingContext` | `profiling.py` | `name`, `report_to`, `is_main_process`, `step`, `metric_prefix` |

## Pseudocode

```python
# fused head, simplified
for tile in chunks(weight, CHUNK):
    logits = hidden @ tile.T + bias_tile                 # cuBLAS, [N, chunk]
    running_max, sum_exp = online_lse_update(running_max, sum_exp, logits)
logp = target_logit - (running_max + log(sum_exp))       # target-excluding variant
return logp, entropy, mean_logit, is_top1

# tree attention block mask
def tree(b, h, q, kv):
    return (kv <= q) & (q < reach[kv])                    # a query sees only its own ancestors
block_mask = create_block_mask(tree, ...)                # compiled once, shared across layers

# selective checkpointing policy
def policy(ctx, op, *args, **kwargs):
    return MUST_SAVE if op in attention_ops else PREFER_RECOMPUTE
```

## Knobs

| Knob | Meaning |
| - | - |
| `chunk_size` | Tile width of the fused head projection. |
| `support_ids`, `score_ids` | Normalize over the sampler's candidate set, and score extra ids. |
| `vocab_size` | Score only the real vocabulary of a padded head. |
| `beta`, `temperature` | Divergence shape in the distillation kernel. |
| `sliding_window` | Tree attention window (cached per value). |
| `activation_offloading` | Trainer flag that enables `get_act_offloading_ctx_manager`. |
| `gradient_checkpointing_kwargs["selective"]` | TRL-only key that turns SAC on in `SFTTrainer`. |
| `report_to` | Where profiling metrics go. |

## How it connects

- **From §02:** the base trainer and configs turn these utilities on.
- **From §04, §05, §06, §07, §08:** `fused_lm_head=True` routes every log-prob through `ChunkedLogProbFunction`.
- **From §10, §11:** tree attention and sparse attention are the attention backends of the packed async rows.
- **From §12:** the distillation loss is `ChunkedDivergenceFunction`.
- **From §13, §14:** selective log-softmax helpers are shared with the self-distillation and GOLD losses.

## Not confirmed

- (not confirmed) The exact Triton tile sizes and shared-memory heuristics chosen at runtime; the constants are computed from device properties, not fixed.
- (not confirmed) Which models actually take the tree Mamba2 / gated delta rule paths. They exist for linear-attention architectures; this guide did not enumerate which checkpoints route to them.
- (not confirmed) How much activation offloading costs in wall time versus the memory it saves. It is a classic bandwidth trade; no numbers were measured here.
