# 10. Optimizer, mixed precision and schedules

> Scope: `megatron/core/optimizer/` (`__init__.py`, `optimizer.py`, `distrib_optimizer.py`, `optimizer_config.py`, `clip_grads.py`, `grad_scaler.py`, `emerging_optimizers.py`, `layer_wise_optimizer.py`, `layer_sharded_muon.py`, `param_norm_constraints.py`, `qk_clip.py`, `cpu_offloading/`), `megatron/core/optimizer_param_scheduler.py`, `megatron/core/fp8_utils.py` and `fp4_utils.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    P["model params (bf16/fp8) + main_grad"] --> G["get_megatron_optimizer: param groups by ParamKey"]
    G --> C["ChainedOptimizer: one per bucket of params"]
    C --> MP["MixedPrecisionOptimizer"]
    MP --> F16["Float16OptimizerWithFloat16Params"]
    MP --> DO["DistributedOptimizer: state sharded over DP"]
    DO --> LW["LayerWiseDistributedOptimizer"]
    MP --> E["base torch optimizer: FusedAdam, AdamW, SGD"]
    E --> MU["or an emerging optimizer: Muon, SOAP, AdaptiveMuon"]
    S["OptimizerParamScheduler"] -->|"lr, wd each step"| E
    F16 --> S
    DO --> S
    DO -->|"all-gather params"| P
```

There are three nested ideas here: a **torch optimizer** (Adam, SGD, Muon) updates weights; a **mixed-precision wrapper** keeps fp32 master weights and handles loss scaling; and a **distributed wrapper** shards optimizer state across data-parallel ranks. A **scheduler** sets the learning rate and weight decay every step.

## What this part does

**Inputs:** gradients accumulated in `main_grad` buffers (section 05), the current step count, and `OptimizerConfig`.

**Outputs:** updated model parameters, the gradient norm, the number of zero grads, and a boolean "step succeeded" (false when inf/nan was found and the step was skipped).

Responsibilities:
- Group parameters so each gets the right hyperparameters (no weight decay on biases and norms, a different LR for embeddings, a different optimizer for experts).
- Convert bf16/fp16 gradients to fp32, unscale, detect inf/nan, clip.
- Update fp32 master weights, then copy them back to the model's lower-precision parameters (re-quantizing to fp8/fp4 if needed).
- Shard optimizer state over DP when `--use-distributed-optimizer` is set.
- Compute the LR and weight decay for this step from the schedule.

## File map

| Path | What it is |
| - | - |
| `optimizer/__init__.py` (1726 lines) | `get_megatron_optimizer()` – the factory; `ParamKey`-based param grouping; standard overrides; expert vs non-expert split; Muon/emerging dispatch. |
| `optimizer/optimizer.py` (2568 lines) | `MegatronOptimizer` (abstract), `MixedPrecisionOptimizer`, `Float16OptimizerWithFloat16Params`, `FP32Optimizer`, `ChainedOptimizer`, `ProxyDict`. |
| `optimizer/distrib_optimizer.py` (3759 lines) | `DistributedOptimizer` (ZeRO-1): shard state over DP, range maps into the grad buffer, param all-gather, checkpoint state. |
| `optimizer/layer_wise_optimizer.py` (1508 lines) | `LayerWiseDistributedOptimizer`: one optimizer shard per layer, so param all-gather and step overlap. |
| `optimizer/optimizer_config.py` (948 lines) | `OptimizerConfig`: every optimizer knob and its validation. |
| `optimizer/clip_grads.py` | `get_grad_norm_fp32`, `clip_grad_by_total_norm_fp32`, `count_zeros_fp32`. |
| `optimizer/grad_scaler.py` | `MegatronGradScaler`, `ConstantGradScaler` (bf16), `DynamicGradScaler` (fp16). |
| `optimizer/emerging_optimizers.py` (1005 lines) | Registry and config mapping for Muon-family optimizers; `TensorParallelMuon`, `TensorParallelAdaptiveMuon`. |
| `optimizer/layer_sharded_muon.py` | Muon with its state sharded per layer. |
| `optimizer/param_norm_constraints.py` | `ParamNormCheck`: norm floors/ceilings on selected weights after each step (for example `embedding_min_norm`). |
| `optimizer/qk_clip.py` | Clipping of Q/K weights by their spectral norm (the "QK-clip" trick). |
| `optimizer/cpu_offloading/hybrid_optimizer.py` | `HybridDeviceOptimizer`: update a fraction of params on CPU, overlap D2H/H2D copies. |
| `optimizer_param_scheduler.py` | `OptimizerParamScheduler`: warmup, decay, WSD, weight decay schedule, per-group overrides. |
| `fp8_utils.py`, `fp4_utils.py` | Quantized-parameter helpers: detect fp8/mxfp8/nvfp4 tensors, copy into quantized params, align sizes, amax history. |

## How it works, step by step

### 1. The factory: `get_megatron_optimizer`

`get_megatron_optimizer()` (`optimizer/__init__.py:1364`) validates the config and then:

1. **Builds param groups.** `_get_param_groups()` walks the model, assigns each parameter a `ParamKey` (by name pattern, attribute or predicate), and applies overrides from `get_standard_config_overrides()` (`:99`):
   - 1-D params and biases get `wd_mult=0` (no weight decay).
   - RMSNorm weights get `rmsnorm_weight_decay_mult` when set.
   - Embedding and output params get `decoupled_lr` / `decoupled_min_lr` when set.
   - MuP overrides (`get_mup_config_overrides`) scale LR and epsilon by width.
2. **Splits expert and non-expert params.** The docstring says "we use separate optimizers for expert parameters and non-expert parameters". A Muon optimizer for hidden matrices and an Adam for everything else are also separate.
3. **Selects the wrapper per model chunk.** `DistributedOptimizer` if `use_distributed_optimizer`, else `Float16OptimizerWithFloat16Params` for bf16/fp16, else `FP32Optimizer`. `LayerWiseDistributedOptimizer` if `use_layer_wise_distributed_optimizer`.
4. **Chains them.** `ChainedOptimizer` behaves like one optimizer: `step()` loops over its children.

The result is a tree of optimizers, not a single object.

### 2. Mixed precision: master weights and loss scaling

`MixedPrecisionOptimizer` (`optimizer.py:915`) is the heart. The model stores activations and weights in bf16/fp16/fp8, but the update happens in fp32:

- **Main params** (`fp32`) are the master copy.
- **Main grads** (`fp32`) are where the backward pass accumulates (the grad buffer from §05).
- **Loss scaling**: for fp16, `DynamicGradScaler` multiplies the loss by a large scale and backs off when inf/nan appears (`hysteresis`, `growth_interval`, `backoff_factor`). For bf16, `ConstantGradScaler` is a no-op because bf16 has the same exponent range as fp32.

`step()` (`:1090`) is:

```python
found_inf = self.prepare_grads()          # copy grads -> main grads, unscale, all-reduce inf flag
if found_inf: return False, None, None
grad_norm = self.clip_grad_norm(self.config.clip_grad)   # global norm over model-parallel groups
num_zeros = self.count_zeros() if log else 0
success = self.step_with_ready_grads()    # optimizer.step(), post-step, main -> model params
return success, grad_norm, num_zeros
```

`_unscale_main_grads_and_check_for_nan()` (`:980`) uses `torch._amp_foreach_non_finite_check_and_unscale_` and then an **all-reduce MAX** of the inf flag over `get_grad_stats_parallel_group()`, so all model-parallel ranks agree on whether to skip.

`clip_grad_norm()` (`:594`) computes the total L2 norm with `get_grad_norm_fp32()` (`clip_grads.py:59`), which reduces over the model-parallel group, and scales grads by `clip_grad / (norm + eps)` when the norm is too large. `grad_norm_skip_threshold` can skip the step entirely when the norm is absurdly large (a spike guard). Separate grad-norm groups (`_get_param_grad_norm_group`) and DSA-indexer-specific clipping are also supported.

### 3. Distributed optimizer: sharding state over DP

`DistributedOptimizer` (`distrib_optimizer.py:196`) is ZeRO-1 applied to Megatron's flat grad buffers:

- The grad buffer is padded to a multiple of DP size and cut into `DP` contiguous shards; each rank owns one (`_build_model_gbuf_param_range_map`, `:275`).
- Each rank keeps optimizer state (Adam's `exp_avg`, `exp_avg_sq`) only for its shard, and runs the optimizer on that shard.
- Before the next forward, it **all-gathers** the updated parameters into the model parameter buffer. `--overlap-param-gather` overlaps this with computation; `--overlap-param-gather-with-optimizer-step` overlaps it with the optimizer step itself.

Memory: optimizer state drops by a factor of DP. Cost: one all-gather of params per step.

`LayerWiseDistributedOptimizer` (`layer_wise_optimizer.py:265`) goes further: a separate optimizer group per layer, so a layer's param gather can overlap with the next layer's optimizer step.

### 4. Precision-aware and quantized optimizers

Megatron supports lowering the *optimizer's own* precision:

- `--use-precision-aware-optimizer` with `main_params_dtype`, `main_grads_dtype`, `exp_avg_dtype`, `exp_avg_sq_dtype` (`optimizer_config.py:286`). For example, bf16 optimizer state with fp32 master weights. It requires the distributed optimizer.
- fp8 model params: the master copy stays fp32, and after the step the updated shard is re-quantized (`quantize_param_shard`, `fp8_utils.py:727`). `--reuse-grad-buf-for-mxfp8-param-ag` reuses the grad buffer for the gathered parameters.
- amax history for delayed scaling is corrected after the step (`correct_amax_history_if_needed`, `:737`).
- fp4 (NVFP4) params get the analogous handling in `fp4_utils.py`.

### 5. Emerging optimizers: Muon and friends

`--optimizer muon` selects an orthogonalized-momentum optimizer for matrix-like weights:

- Momentum `M = mu * M + G`.
- Orthogonalize `M` with a few Newton-Schulz iterations (`muon_num_ns_steps`, 5 by default) to get an approximately orthogonal update `O`.
- Update `W -= lr * O * scale`.

`TensorParallelMuon` (`emerging_optimizers.py:291`) does this with TP-sharded weights, choosing a TP mode (`duplicated`, `sharded`, ...) per bucket. `layer_sharded_muon.py` shards the state per layer. Embeddings, biases and norms are excluded (`_is_muon_excluded`) and handled by the scalar optimizer (`muon_scalar_optimizer='adam'`). SOAP/Shampoo (`soap_use_kl_shampoo`, `soap_shampoo_beta`) and `AdaptiveMuon` are also in the registry. `muon.py` is only a backward-compatible shim.

### 6. The scheduler

`OptimizerParamScheduler` (`optimizer_param_scheduler.py:145`) is called once per step:

- **Warmup:** linear from `init_lr` to `max_lr` over `lr_warmup_steps`.
- **Decay:** `constant`, `linear`, `cosine`, `inverse-square-root`, or `WSD` (warmup-stable-decay, with a `linear`/`cosine`/`exponential`/`minus_sqrt` decay phase).
- **Floor:** never below `min_lr`; past `lr_decay_steps` it stays at `min_lr`.
- **Per-group:** `max_lr`, `min_lr` and `wd_mult` can be overridden per param group (`ParamGroupOverride`), which is how embeddings get a decoupled LR.
- **Weight decay:** interpolated from `start_wd` to `end_wd`, multiplied by `wd_mult`.
- **Rescale:** `_apply_lr_rescale` supports a step-wise LR multiplier schedule.

The scheduler state is checkpointed next to the optimizer state, so a resumed run continues the same curve.

### 7. Post-step constraints

After `optimizer.step()`, `_post_optimizer_step()` applies optional transforms to the main params before they are copied back:

- `ParamNormCheck` enforces norm floors/ceilings (for example `--embedding-min-norm`, or a custom recipe) and synchronizes across ranks that hold tied copies.
- QK-clip rescales Q/K weights when their spectral norm exceeds a bound.
- Rounding (`rounding.py`) can round main params to a grid (for stochastic rounding experiments).

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `OptimizerConfig` | `optimizer_config.py:220` | `lr`, `min_lr`, `weight_decay`, `optimizer`, `use_distributed_optimizer`, `clip_grad`, `adam_eps`, `muon_*`, `exp_avg_dtype`, `main_params_dtype`, `overlap_param_gather`, `optimizer_cpu_offload`, ... |
| `MegatronOptimizer` | `optimizer.py:316` | `optimizer` (torch), `config`, `init_state_fn`, `param_groups`. |
| `MixedPrecisionOptimizer` | `optimizer.py:915` | adds `grad_scaler`, `found_inf`, `_dummy_overflow_buf`. |
| `Float16OptimizerWithFloat16Params` | `optimizer.py:1243` | `model_float16_params_this_group`, `main_params`, `main_grads`, `grad_norm`. |
| `DistributedOptimizer` | `distrib_optimizer.py:196` | `model_chunks`, `per_model_buffers`, `data_parallel_group`, `model_param_to_main_param`, `gbuf_ranges`, `optimizer_shard`. |
| `LayerWiseDistributedOptimizer` | `layer_wise_optimizer.py:265` | per-layer optimizer groups and their param-gather scheduling. |
| `OptimizerParamScheduler` | `optimizer_param_scheduler.py:145` | `max_lr`, `min_lr`, `init_lr`, `lr_warmup_steps`, `lr_decay_steps`, `lr_decay_style`, `start_wd`, `end_wd`, `num_steps`. |
| `HybridDeviceOptimizer` | `cpu_offloading/hybrid_optimizer.py` | `cpu_optimizer`, `gpu_optimizer`, `offload_fraction`, overlap flags. |

## Pseudocode

```python
# construction
param_groups = group_params(model, key=lambda p: ParamKey(name=..., attr=..., predicate=...))
apply_overrides(param_groups, standard_overrides(config))    # wd=0 for 1-D, decoupled lr for embeddings
base_opts = [FusedAdam(g, lr=..., betas=...) for g in param_groups]      # or Muon for hidden matrices
wrapped = [DistributedOptimizer(o, config, ...) if config.use_distributed_optimizer
           else Float16OptimizerWithFloat16Params(o, config, scaler) for o in base_opts]
opt = ChainedOptimizer(wrapped)
sched = OptimizerParamScheduler(opt, max_lr, min_lr, warmup, total, decay_style)

# one training step
lr, wd = sched.get_lr(group), sched.get_wd(group)
success, grad_norm, num_zeros = opt.step()
sched.step(1)

# inside MixedPrecisionOptimizer.step
main_grads = copy_model_grads_to_main_grads()
inf = unscale_and_all_reduce_max(main_grads, scaler.inv_scale)
if inf: scaler.update(True); return False
grad_norm = clip_grad_norm(main_grads, config.clip_grad)
optimizer.step()                     # updates fp32 main params (on the DP shard)
post_optimizer_step()               # norm constraints, QK clip
copy_main_params_to_model_params()   # cast/quantize back to bf16/fp8; DP all-gather if sharded
scaler.update(False)
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--optimizer` | `OptimizerConfig.optimizer` | `adam`, `sgd`, `muon`, `soap`, ... |
| `--lr`, `--min-lr`, `--lr-decay-style`, `--lr-warmup-fraction` / `--lr-warmup-samples` | `OptimizerParamScheduler` | LR schedule. |
| `--weight-decay`, `--weight-decay-incr-style` | `OptimizerConfig`, scheduler | Decay and its schedule. |
| `--clip-grad` | `OptimizerConfig.clip_grad` | Global grad-norm clip (default 1.0). |
| `--use-distributed-optimizer` | `OptimizerConfig` | ZeRO-1 sharding of optimizer state. |
| `--use-layer-wise-distributed-optimizer` | `OptimizerConfig` | Per-layer sharding. |
| `--overlap-param-gather`, `--overlap-param-gather-with-optimizer-step` | `OptimizerConfig` | Hide the DP all-gather. |
| `--use-precision-aware-optimizer`, `--exp-avg-dtype`, `--exp-avg-sq-dtype`, `--main-params-dtype` | `OptimizerConfig` | Lower-precision optimizer state. |
| `--optimizer-cpu-offload`, `--optimizer-offload-fraction` | `OptimizerConfig` | Move part of the update to CPU. |
| `--adam-eps`, `--adam-beta1`, `--adam-beta2` | `OptimizerConfig` | Adam details. |
| `--muon-num-ns-steps`, `--muon-tp-mode`, `--muon-scalar-optimizer` | `OptimizerConfig` | Muon details. |
| `--decoupled-lr`, `--decoupled-min-lr` | `OptimizerConfig` | Separate LR for embeddings/output. |
| `--fp8-param-gather`, `--reuse-grad-buf-for-mxfp8-param-ag` | `OptimizerConfig` | fp8/master-weight interplay with DP all-gather. |

## How it connects

- **Gets from §01:** `get_megatron_optimizer` is called once during init; the step is driven by the training loop and `train_step`.
- **Gets from §05:** `main_grad` buffers, the DDP grad-buffer layout, and the DP groups that `DistributedOptimizer` shards over.
- **Gets from §02:** the model-parallel groups used for grad-norm and inf reductions.
- **Gets from §09:** expert params form their own optimizer groups, and EP changes which ranks own which expert weights.
- **Gives to §12:** optimizer state (fp32 master weights, moments, scheduler step) is part of every checkpoint, in both reshardable and DP-zero formats.
- **Gives to §13:** CPU offload and CUDA-graphed optimizer steps are memory/speed tricks in the same family.
- **Gives to §14/§15:** RL and PEFT reuse the same wrappers with frozen params or fewer groups.

## Not confirmed

- I did not run an optimizer step. The flow is read from the code.
- The exact set of param-group overrides depends on the model family and on `config_overrides` passed by the caller; I described the standard defaults only.
- Muon's mathematical details (Newton-Schulz coefficients, TP modes) live in `emerging_optimizers.py`; I read the class structure and config mapping, not every kernel.
- The checkpoint state formats of `DistributedOptimizer` have many legacy variants; I did not trace all loaders.
