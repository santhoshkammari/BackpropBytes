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
