# 15. Post-training and the Hugging Face bridge

> Scope: `megatron/rl/` (`train_rl.py` entry, `agent/`, `inference/`, `types/`, `rollout_bank.py`, `training_setup.py`, `rl_utils.py`, `README.md`), `megatron/training/distillation/` (`cached_logits_loss.py`, `logits_saver.py`, `utils.py`), `megatron/post_training/` (`model_config.py`, `model_hooks.py`, `loss_func.py`, `generate.py`, `checkpointing.py`), `megatron/training/peft/` (`config.py`, `transform.py`), and `megatron/bridge/` (`conversion/`, `hf_pretrained/`, `models/`). Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    HF["HF model / checkpoint"] --> BR["bridge: AutoBridge + MegatronModelBridge"]
    BR --> MG["Megatron model"]
    MG --> RL["RL: agents collect rollouts, GRPO updates"]
    MG --> KD["distillation: teacher logits, KL loss"]
    MG --> PT["post-training: ModelOpt quantize, draft, LSQ"]
    MG --> PE["PEFT: LoRA adapters"]
    RL --> INF["inference engine (section 14)"]
    INF --> RL
    RL --> CK["checkpoint (section 12)"]
    KD --> CK
    PT --> CK
    PE --> BR2["bridge: export adapter back to HF"]
    BR2 --> HF
```

Training does not end at pretraining. This subsystem is the loop around a trained model: convert it from or to HF, specialize it with RL, distillation or LoRA, quantize it, and serve it. The bridge is the common entry and exit.

## What this part does

**Inputs:** a Megatron or HF checkpoint, an RL environment (an agent), a teacher model or cached teacher logits, a PEFT/quantization config.

**Outputs:** an updated Megatron checkpoint, an HF checkpoint or adapter, or a quantized/draft model. For RL: rollouts with rewards, and the policy updates that follow.

Four sub-areas:

| Area | Question |
| - | - |
| Bridge | How do HF weights become Megatron weights (and back) across any TP/PP? |
| RL | How are rollouts generated, scored and turned into policy gradient updates? |
| Distillation | How is a teacher's distribution transferred to the student? |
| PEFT / post-training | How are LoRA adapters and ModelOpt quantization applied? |

## File map

| Path | What it is |
| - | - |
| `bridge/conversion/auto_bridge.py` (2900+ lines) | `AutoBridge`: the front door. `from_hf_pretrained`, `import_ckpt`, `export_ckpt`, `load_hf_weights`, `export_hf_weights`, `save_hf_pretrained`, `push_to_hub`. |
| `bridge/conversion/model_bridge.py` | `MegatronModelBridge`: orchestrates conversion via a mapping registry; `hf_config_to_model_config`, `load_weights_hf_to_megatron`. |
| `bridge/conversion/mapping_registry.py`, `param_mapping.py` | `MegatronMappingRegistry` and `MegatronParamMapping` (name mapping plus tensor transform). |
| `bridge/conversion/peft_bridge.py`, `quant_bridge.py`, `fp8_export.py` | Adapter, quantization and fp8 export paths. |
| `bridge/hf_pretrained/` | Thin `PreTrainedCausalLM` wrappers over Hugging Face configs and state. |
| `bridge/models/` | One package per architecture family: `llama`, `qwen`, `deepseek`, `gemma`, `glm`, `kimi`, `nemotron`, `gpt_oss`, and more. |
| `rl/README.md` | The RL design notes: agent/environment, trainer, inference interface, run modes, off-policy generation. |
| `rl/agent/` | `api.py` (agent base classes, `RolloutRequest`, `GroupedRolloutRequest`), `huggingface_dataset_agent.py`, `pass_at_evaluation_agent.py`, `remote_agent.py`, `reward_only_agent.py`, `weighted_multi_task.py`, `rollout_pipeline.py`. |
| `rl/inference/` | `InferenceInterface` (abstract), `ReturnsRaw`, `ReturnsTokens`, `ReturnsLogProbs`; `megatron.py` (the Megatron engine implementation), `disagg.py`, `chat_interface.py`. |
| `rl/types/rollout.py` | `Rollout`, `TokenRollout`, `RolloutGroup`, statuses. |
| `rl/rollout_bank.py` | Durable rollout bank: completed groups persisted to Lustre with sidecar binaries, restart-safe. |
| `rl/training_setup.py`, `rl_utils.py` | Building the RL run: optimizer, reference model, GRPO loss (`calculate_grpo_loss`), log-prob passes. |
| `train_rl.py` | The RL entry point; reuses the pretraining loop and swaps the data source for rollouts. |
| `training/distillation/cached_logits_loss.py` (1400+ lines) | `TeacherTarDataset`, `CachedLogitsKDLoss`, `topk_kl_div`, `StudentLogitsCapture`, `make_teacher_tar_dataset`. |
| `training/distillation/logits_saver.py` | `LogitsSaverHooks`: save teacher logits during a teacher pass. |
| `training/distillation/utils.py` | Tar format, packing layout (`PackedLogitsLayout`), CP slicing and reassembly, logprobs resharding. |
| `post_training/model_config.py` | Build a distillation or ModelOpt model config from args. |
| `post_training/model_hooks.py` | `PreWrapHook`s: restore ModelOpt state, freeze for QAD, LSQ, TE load hooks, teacher build and KD conversion. |
| `post_training/loss_func.py` | The post-training loss function. |
| `post_training/generate.py` | `simple_speculative_generate`. |
| `training/peft/config.py`, `training/peft/transform.py` | `LoRAConfig` and `apply_lora(model, config, pg_collection=...)`. |

## How it works, step by step

### 1. The bridge: HF ↔ Megatron

`AutoBridge` (`auto_bridge.py:442`) is the public API. `AutoBridge.from_hf_pretrained("meta-llama/...")` (`:698`) reads the HF config, selects the right `MegatronModelBridge` subclass from the registry, and builds a Megatron `ModelConfig`.

The conversion is a three-level pattern:

1. **`MegatronModelBridge`** (`model_bridge.py:541`) orchestrates. It maps the HF config to a Megatron config (`hf_config_to_model_config`, `:991`), builds a list of `WeightConversionTask`s (each pairs a Megatron param with one or more HF params), and streams them.
2. **`MegatronMappingRegistry`** says *which* Megatron name corresponds to which HF name, per architecture, via `AutoMapping` / `ParamMapping` entries.
3. **`MegatronParamMapping`** does the *tensor math*: split a fused QKV, un-permute RoPE, gather across TP shards, transpose.

Because the mapping is written in global parameter names and the Megatron shard is computed at load time, the same bridge works for any TP/PP/EP. `load_weights_hf_to_megatron()` (`:1703`) and `stream_weights_hf_to_megatron()` (`:1916`) do the import; `export_hf_weights()` and `save_hf_pretrained()` do the reverse. `import_ckpt` / `export_ckpt` (`auto_bridge.py:2107`, `:2189`) go through a checkpoint directory instead of live weights; `push_to_hub()` uploads.

`bridge/models/` holds one package per architecture family, so adding a model means adding a config, a mapping registry and (rarely) a custom mapping.

### 2. RL: rollouts and GRPO

`train_rl.py` reuses the pretraining loop (`pretrain()` from `megatron.training`) but replaces the data iterator with a rollout pipeline. The design in `rl/README.md` separates:

- **Agent / environment** – takes an `InferenceInterface` handle, runs an episode (possibly multi-turn), returns `Rollout` or `EvaluationResponse` objects with rewards. `rl/agent/api.py` defines `RolloutRequest`, `GroupedRolloutRequest`, `EpisodeResult`, `GroupRolloutParams` (`run_episode`, `build_rollout`).
- **Trainer / evaluator** – drives the control flow: how many groups, how many rollouts per group, when to evaluate.
- **Inference interface** (`rl/inference/inference_interface.py:15`) – `generate()` plus `prepare_request()`. Implementations: Megatron engine (`megatron.py`), disaggregated (`disagg.py`), chat (`chat_interface.py`), or a remote agent.

The algorithm is GRPO (group relative policy optimization): for each prompt, sample a group of completions, score each with the reward, and use the group's mean reward as the baseline. `calculate_grpo_loss` in `rl_utils.py` takes the new log-probs, the old-policy log-probs and the reference log-probs, forms the importance ratio, clips it, and adds the KL term against the reference model. That is why the README lists two trainer log-prob passes per step: old policy, then reference policy.

The training loop stores rollouts in `RolloutGroup`s and writes completed groups to the **rollout bank** (`rollout_bank.py`): a manifest plus generations of append-only JSONL ledgers and binary sidecars for tokens, log-probs and masks. A restart replays the active generation, so work already generated is not lost to a 4-hour SLURM limit.

**Off-policy generation** (`--rl-partial-rollouts --rl-generation-lag L`) overlaps inference with training: while training consumes step N, the engine generates for N+1, N+2, ... A lag of `L` means consumed rollouts came from a policy `L` updates old. Larger lag = more throughput, more staleness. `--rl-rollout-only`, `--rl-skip-optimizer`, `--rl-skip-trainer-logprobs` and `--skip-train` trim the run to rollouts or evaluation only.

Weights move from the trainer to the inference engine by **refit** (section 12, `megatron/core/resharding`), which is why the resharding subsystem exists primarily for RL.

### 3. Distillation: cached teacher logits

Knowledge distillation trains the student on the teacher's distribution. Megatron's version can run the teacher once and cache its logits:

1. **Teacher pass:** `LogitsSaverHooks` (`logits_saver.py:116`) saves per-token log-probs (top-k compressed) into tar shards, one per DP rank, with metadata (iteration, sample range, packing layout, CP layout).
2. **Storage:** `utils.py` defines the tar entry (`LogprobsTarEntry`, `V2LogprobsTarEntry`) and helpers to slice for CP, reassemble, reshard and read.
3. **Student training:** `TeacherTarDataset` (`cached_logits_loss.py:202`) is an `IterableDataset` that reads the tar shards and pairs each student batch with the teacher's cached distribution (`LegacyTeacherTarDataset` handles the old format).
4. **Loss:** `CachedLogitsKDLoss` (`:1198`) computes `topk_kl_div()` (`:1130`) between the student logits and the teacher's top-k distribution, plus optional hard-label loss. `StudentLogitsCapture` (`:133`) grabs the student logits for the comparison.

The v2 format packs indices into low bits plus a 17th bit, which is why `unpack_indices` / `v2_unpack_indices` exist: the cache is designed to be small on disk and cheap to read.

### 4. Post-training: ModelOpt, quantization, speculative drafts

`megatron/post_training/` integrates NVIDIA ModelOpt:

- `model_config.py` builds the model config from args, including the distillation config (`distillation_config_from_args`, `:30`) and the teacher config (`_load_teacher_model_config`, `:75`).
- `model_hooks.py` returns `PreWrapHook`s that run before DDP wrapping: restore ModelOpt state (`restore_modelopt_state_hook`), freeze for quantization-aware distillation (`qad_freeze_hook`), soften weights with LSQ scales (`lsq_hook`), build the teacher and convert for KD (`kd_convert_hook`).
- `generate.py` has `simple_speculative_generate`, a minimal draft-model generation loop.
- `non_loss_data_func.py` reports draft acceptance length, a metric for speculative decoding quality.

### 5. PEFT: LoRA

`apply_lora(model, config, pg_collection, training=True)` (`peft/transform.py:259`) walks the model and wraps selected linear modules with LoRA adapters (`_wrap`, `:38`): a low-rank `A` and `B` pair added to the frozen weight. `LoRAConfig` (`peft/config.py`) selects which modules, the rank and alpha. Because the wrapper is a normal `MegatronModule`, adapters are sharded, optimized and checkpointed like any other parameter. `bridge/conversion/peft_bridge.py` and `AutoBridge.export_adapter_weights()` / `save_hf_adapter()` export the adapter back to the HF PEFT format.

### 6. Bridge internals: mapping classes

The tensor math lives in `MegatronParamMapping` subclasses (`param_mapping.py:216`). The base class states its four jobs: format transformation, TP distribution and gathering, PP broadcasting, and wildcard resolution. It gives subclasses helpers for all of them: `broadcast_from_pp_rank`, `broadcast_obj_from_pp_rank`, `broadcast_tensor_to_tp_ranks`, `scatter_to_tp_ranks`, `gather_from_tp_ranks`. Each concrete mapping implements `hf_to_megatron()` and `megatron_to_hf()`.

The main mappings:

| Mapping | What it handles |
| - | - |
| `DirectMapping` (`:1254`) | Same layout on both sides. |
| `ColumnParallelMapping` (`:1285`) | The HF tensor is sharded along the output dimension. |
| `RowParallelMapping` (`:1513`) | Sharded along the input dimension. |
| `ReplicatedMapping` (`:1708`) | Every TP rank holds the full tensor. |
| `AutoMapping` (`:1780`) | Resolves `*` wildcards and infers the layout from the Megatron module. |
| `QKVMapping` (`:2158`) | Splits or merges a fused QKV into Q, K, V. |
| `QKVGMapping` (`:2450`) | The gated variant (Q, K, V, gate). |
| `KVMapping` (`:2526`) | Key and value only (MLA and similar). |
| `GatedMLPMapping` (`:3166`) | Fused gate/up MLP to two HF matrices. |
| `FusedExpertMapping` (`:3552`), `FusedGatedExpertMapping` (`:3649`) | Per-expert stacks, with shape alignment (`_align_expert_weight_to_shape`, `:3499`). |
| `ChunkedMapping` (`:2719`) and the Mamba/GDN variants (`MambaInProjMapping` `:2599`, `GDNConv1dMapping` `:2809`, `GDNLinearMapping` `:2858`) | Chunked state-space weights. |

A `WeightConversionTask` (`model_bridge.py:259`) pairs one Megatron weight tuple with one or more HF weight tuples and the mapping between them. Only the PP rank that owns a layer reads it; the other PP ranks receive it through the broadcast helpers, which is why the same conversion works at any PP degree. `MegatronMappingRegistry` holds the ordered rules and resolves a name to a mapping, and `LocalHFParamSpec` / `LocalHFParam` (`param_mapping.py:80`, `:186`) describe the HF side, including native MXFP8 pairs (`LocalMXFP8Param`, `:127`). `export_if_missing_from_source` (`:268`) marks weights that the source checkpoint does not contain but that should still be written on export.

### 7. RL plumbing

The RL loop is a data pipeline around the training loop:

- **Rollout types** (`rl/types/rollout.py`): a `Rollout` holds a trajectory, a reward, environment and problem ids, log-probs, a generation mask and a status; a `RolloutGroup` groups the rollouts of one prompt with a `batch_id` and `uid`.
- **Agents** (`rl/agent/`) produce them: a hugging-face dataset agent, a pass-at-k evaluation agent, a remote agent, a reward-only agent, a weighted multi-task agent, driven by `rollout_pipeline.py`. `RolloutRequest` / `GroupedRolloutRequest` (`agent/api.py`) are the request shapes.
- **The rollout bank** (`rollout_bank.py:206`) makes generation restart-safe. It is a single-writer store (rank 0 only) with a `MANIFEST.json` holding the active generation, a timeline id, `trained_through` and the segment list (`:237`). Each generation is a directory of append-only JSONL ledgers plus binary sidecars for tokens, log-probs and masks, tracked by running offsets (`:217`). The manifest is written atomically and the directory is fsynced (`_fsync_directory`, `:197`), a consumed marker records what training has read, and inactive generations are garbage-collected (`_garbage_collect_generations`, `:281`). If the directory is non-empty but the manifest is missing, it refuses to start rather than overwrite data (`:227`). `maybe_compact_rollout_bank()` and `max_bytes` keep it bounded.
- **Trajectory preparation**: `prepare_trajectories()` (`rl_utils.py:2333`) and `prepare_data_for_update()` (`:2563`) turn rollouts into training samples; `get_grpo_data_iterator()` (`:2896`) feeds the loop.
- **Advantages**: `calculate_grpo_advantages()` (`:1473`) subtracts the group mean reward and divides by the group standard deviation, so only relative quality within a prompt matters.

`calculate_grpo_loss()` (`:3186`) is the objective. Its inputs are the current, old-policy and reference log-probs, advantages, separate lower/upper clamp epsilons, `kl_beta`, `entropy_weight`, and optionally the inference engine's log-probs plus a truncation coefficient. It returns the per-token loss, the KL term, the ratios, the entropy term and two truncation flags. The core is the usual GRPO/PPO shape:

```text
ratio   = exp(current_logprobs - old_logprobs)
clamped = clamp(ratio, 1 - eps_low, 1 + eps_up)
loss    = -min(ratio * A, clamped * A) + kl_beta * KL(pi || pi_ref) - entropy_weight * H
```

Two details are worth knowing. First, when `inference_logprobs` is given, an importance-sampling correction accounts for the fact that the rollouts came from the inference engine's policy, not the trainer's, with an optional truncation coefficient. That is the math behind off-policy generation (`--rl-partial-rollouts --rl-generation-lag`). Second, the function handles packed sequences: advantages are per sequence, but log-probs are one flat bin, so `seq_starts`/`seq_lengths` map each sequence's advantage onto its tokens, remembering that log-probs are one token shorter than the sequence (`:3246`).

The log-prob passes are themselves expensive, which is why `vocab_parallel_selective_log_softmax()` (`:1213`) exists: `_VocabParallelSelectiveLogProbs` (`:1093`) computes only the log-probs at the sampled token ids, chunking the vocab dimension to keep the temporary buffers near a 512 MiB target (`_vp_chunk_tokens`, `:1088`), and `_CPScatterCache` / `_scatter_for_context_parallel()` (`:1242`, `:1309`) place the results correctly under context parallelism.

Weight movement from trainer to engine goes through `refit_inference_model()` (`:164`) and is checked by `verify_model_weights_swap()` (`:257`); `inference_model_alloc_context()` (`:153`) controls when the inference model's memory exists.

### 8. Distillation internals

The cached-logits path splits into a teacher pass and a student pass.

**Teacher pass.** `LogitsSaverHooks` writes one tar shard per DP rank, named from the DP rank and the iteration or sample range (`batched_tar_filename`, `v2_batched_tar_filename`, `utils.py:426`, `:431`). Each entry (`LogprobsTarEntry`, `:707`; `V2LogprobsTarEntry`, `:714`) carries metadata (iteration, sample range, packing layout, CP layout, vocab, saved DP size) and a payload of top-k log-probs and global vocab indices.

**Storage tricks.** The cache is designed to be small and cheap to read:

- v2 packs the indices into the low bits of a tensor plus a separate 17th bit (`v2_pack_indices`, `:671`; `v2_unpack_indices`, `:689`), and `unpack_indices` (`:662`) reads the v1 layout.
- Under context parallelism, the logits are sliced per CP rank (`slice_tensor_for_cp_rank`, `:531`) and reassembled on read (`reassemble_cp_sequence`, `:594`) using the zigzag document order (`_document_zigzag_index`, `:469`).
- `PackedLogitsLayout` (`:277`) describes the packing so a sample can be cut back out of a flat bin.
- `LogprobsReshardPlan` (`:1226`) and `TarShardPrefetcher` (`:1143`) let a run read shards written with a different DP size (`detect_saved_dp_size`, `:992`) and prefetch them.
- `quarantine_contained_tars()` (`:1015`) moves corrupt tar files aside instead of failing the whole run.

**Student pass.** `TeacherTarDataset` (`cached_logits_loss.py:202`) is an `IterableDataset` that pairs each student batch with the teacher's distribution, `StudentLogitsCapture` (`:133`) grabs the student logits, and `CachedLogitsKDLoss` (`:1198`) computes the loss. `topk_kl_div()` (`:1130`) is the numerically careful part:

1. A TP-aware softmax: the max is all-reduced with `MAX`, the sum of exponentials with `SUM`, because each TP rank only holds a slice of the vocabulary (`:1144`).
2. The student's log-probs are gathered at the teacher's top-k indices, but only the indices that fall in this rank's vocab shard (`offset = local_vocab_size * tp_rank`, `:1156`); the rest are masked out.
3. With `add_ghost_token`, the residual probability mass outside the top-k is folded into one extra "ghost" token on both sides (`:1168`), so the KL is over a complete distribution.
4. The forward KL `Σ p_T (log p_T − log p_S)` is summed over the top-k dimension and transposed back to `[batch, sequence]` (`:1187`).

The teacher pass can run once and be reused for many student runs; that is the whole point of the cache.

### 9. PEFT internals

`LoRAConfig` (`peft/config.py:13`) is richer than the name suggests. Defaults adapt `linear_qkv`, `linear_proj`, `linear_fc1` and `linear_fc2`, with `exclude_modules` taking precedence, `dim=32`, `alpha=32`, optional dropout before or after the low-rank pair, separate A/B init methods, and a `lora_dtype`. Beyond the basics it has:

- `canonical_qkv_projections` (separate Q, K, V adapters on a fused base) and `canonical_mlp_projections`.
- `share_expert_adapters`, `experts_shared_outer_loras` and `normalize_moe_lora` for MoE: the config docstring has a table of which of FC1 A/B and FC2 A/B are shared or per-expert (`:57`).
- `sequence_parallel_input_regather` and `a2a_experimental` for the parallel adapter communication.
- `validate()` (`:78`), which checks the settings without needing a runtime.

`_wrap()` (`transform.py:38`) handles each module type. A plain `nn.Linear` becomes `LoRALinear` around a `LinearAdapter`, with A and B initialized by the configured schemes. Parallel linears get `ParallelLinearAdapter`, grouped experts get `GroupedExpertLinearAdapter` or `SharedOuterGroupedExpertAdapter`, and the effective rank is adjusted for TP and expert layout (`get_effective_lora_dim`, `align_expert_dim_for_tp`). The long list of `NotImplementedError`s is the compatibility surface: no router LoRA, no LoRA with the inference-optimized transformer implementation, no LoRA on megakernel-backed routed experts, no LoRA on fused MLA Q-up projection, and a few more. Each says exactly which flag to disable or which projection to exclude, which is more useful than a silent no-op.

### 10. Post-training and ModelOpt

`megatron/post_training/` wires NVIDIA ModelOpt into the run through `PreWrapHook`s (`model_hooks.py`), which execute before DDP wrapping:

| Hook | What it does |
| - | - |
| `restore_modelopt_state_hook` | Restores quantization state saved next to the checkpoint. |
| `qad_freeze_hook` | Freezes weights for quantization-aware distillation. |
| `lsq_hook` | Applies learned step-size quantization scales. |
| TE load hooks | Load Transformer Engine state before wrapping. |
| `kd_convert_hook` | Builds the teacher and converts the model for KD. |

`model_config.py` builds the model config from args, including `distillation_config_from_args()` (`:30`) and `_load_teacher_model_config()` (`:75`). `loss_func.py` is the post-training loss, `generate.py` provides `simple_speculative_generate`, and `non_loss_data_func.py` reports the draft acceptance length, the metric that tells you whether speculative decoding is actually paying off.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `AutoBridge` | `auto_bridge.py:442` | `_model_bridge`, HF config, Megatron model config, conversion tasks. |
| `MegatronModelBridge` | `model_bridge.py:541` | `MODEL_CONFIG_CLASS`, `mapping_registry()`, conversion task list. |
| `MegatronMappingRegistry` | `mapping_registry.py` | Ordered list of `ParamMapping` / `AutoMapping` rules. |
| `InferenceInterface` | `rl/inference/inference_interface.py:15` | `generate(prompt, **gen_args)`; subclasses `ReturnsRaw`, `ReturnsTokens`, `ReturnsLogProbs`. |
| `Rollout` / `TokenRollout` | `rl/types/rollout.py` | `trajectory`, `reward`, `env_id`, `problem_id`, `logprobs`, `generation_mask`, `rollout_status`. |
| `RolloutGroup` | `rl/types/rollout.py` | `rollouts`, `batch_id`, `index_in_batch`, `uid`. |
| `TeacherTarDataset` | `cached_logits_loss.py:202` | Teacher tar shards, packing layout, CP slicing, metadata. |
| `CachedLogitsKDLoss` | `cached_logits_loss.py:1198` | KD temperature, top-k, hard-loss weight, teacher dataset. |
| `MegatronLLM` | `apis/llm.py:20` (section 14) | The inference interface the RL agents call. |

## Pseudocode

```python
# ---------- bridge ----------
bridge = AutoBridge.from_hf_pretrained("meta-llama/Llama-3-8B")
model = bridge.get_model()                       # Megatron model, any TP/PP
bridge.load_hf_weights(model)                    # HF tensors -> sharded Megatron tensors
# ... train ...
bridge.save_hf_pretrained(model, "/out/llama-hf")

# ---------- RL (GRPO) ----------
for step in range(num_steps):
    group = agent.run_group(prompt, n=group_size, inference=inference_interface)
    #   each rollout: tokens, logprobs, reward
    rewards = [r.reward for r in group]
    advantages = (rewards - mean(rewards)) / (std(rewards) + eps)
    old_logprobs = trainer_logprobs(group)           # old policy pass
    ref_logprobs = reference_logprobs(group)         # reference policy pass
    for mb in microbatches(group):
        new_logprobs = model.forward(mb)             # current policy
        ratio = exp(new_logprobs - old_logprobs)
        loss = -min(ratio * advantages,
                    clip(ratio, 1 - eps, 1 + eps) * advantages).mean()
        loss += kl_coeff * kl(new_logprobs, ref_logprobs)
        loss.backward()
    optimizer.step()
    if refit_needed: swap_model_weights(model, inference_model, refit_method="nccl")

# ---------- distillation ----------
teacher_logits_to_tar(teacher, dataloader, "/cache/teacher")     # once
for batch in loader:
    student_logits = model(batch)
    teacher_topk = TeacherTarDataset("/cache/teacher")[batch.meta]
    loss = topk_kl_div(student_logits, teacher_topk, temperature=T) + ce_loss(...)
    loss.backward()

# ---------- LoRA ----------
apply_lora(model, LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=16, alpha=32),
           pg_collection=pg_collection)
# only adapter params require grad; export with bridge.save_hf_adapter()
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--hf-checkpoint` / `--save-hf` | `AutoBridge` | Import/export paths. |
| `--lora-dim`, `--lora-alpha`, `--lora-target-modules` | `LoRAConfig` | LoRA shape and placement. |
| `--grpo-iterations`, `--grpo-prompts-per-step`, `--grpo-group-size` | RL training setup | GRPO batch shape. |
| `--rl-partial-rollouts`, `--rl-generation-lag` | RL training setup | Off-policy overlap and staleness. |
| `--rl-rollout-only`, `--rl-skip-optimizer`, `--rl-skip-trainer-logprobs`, `--skip-train` | `train_rl.py` | Run modes. |
| `--rl-offload-optimizer-during-inference` | RL training setup | Free optimizer memory while the engine runs. |
| `--distillation-*` (teacher checkpoint, temperature, top-k) | `post_training/model_config.py` | Distillation setup. |
| `--kd-teacher-checkpoint`, `--logits-saver-*` | `post_training/checkpointing.py`, `logits_saver.py` | Teacher weights and cached-logits saving. |
| `--export-quant-*`, `--modelopt-*` | `bridge/conversion/quant_bridge.py`, `post_training/arguments.py` | Quantized export (fp8, mxfp8). |

## How it connects

- **Gets from §01/§04:** RL reuses the pretraining loop and pipeline schedule.
- **Gets from §10:** GRPO updates use the same optimizer stack; LoRA adds its own param groups.
- **Gets from §12:** adapter and full checkpoints, plus the resharding/refit planner that moves weights from trainer to inference.
- **Gets from §14:** RL rollouts are generated by the inference engine; the agent calls its `generate()`.
- **Gives to §12:** adapter and distilled checkpoints are saved in the same formats.
- **Gives to §14:** the bridge exports HF weights, and RL refits the engine.
- **Whole guide:** `pretrain_gpt.py` (section 01) is the pretraining entry; `train_rl.py` is its post-training sibling.

## Not confirmed

- I did not run RL, distillation or a bridge conversion. The behavior is read from the code and the READMEs.
- `megatron/rl/README.md` says Megatron-RL is under active development and not yet usable by external users; some parts are not released.
- The bridge mapping for each architecture is a large per-model registry; I read the framework, not every model's mapping.
- ModelOpt is an optional external package; I read the integration points, not its internals.
- LoRA's exact module selection depends on the model family's linear names; I described the mechanism.
