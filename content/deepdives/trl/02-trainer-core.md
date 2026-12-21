# 02. The trainer core: base classes, configs, callbacks and shared utilities

> Scope: `trl/trainer/__init__.py`, `base_config.py`, `base_trainer.py`, `model_config.py`, `callbacks.py`, `utils.py`, `trl/distributed.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    TA["transformers.TrainingArguments"] --> BC["_BaseConfig (base_config.py)"]
    BC --> CFG["SFTConfig, DPOConfig, GRPOConfig, ... each trainer's config"]
    T["transformers.Trainer"] --> BT["_BaseTrainer (base_trainer.py)"]
    BT --> TR["SFTTrainer, DPOTrainer, GRPOTrainer, ... one file each"]
    MC["ModelConfig (model_config.py)"] --> SCRIPT["scripts: model_init_kwargs, PEFT, quantization"]
    U["trainer/utils.py: pad, selective_log_softmax, RepeatSampler, fused LM head, MFU"] --> TR
    CB["trainer/callbacks.py: SyncRefModelCallback, RichProgressCallback, LogCompletionsCallback, WeaveCallback, BEMACallback"] --> TR
    DB["DistributedBackend (distributed.py)"] --> TR
    CFG --> TR
```

Every trainer in TRL is a thin subclass of `_BaseTrainer`, which is a subclass of the Hugging Face `Trainer`. Every config is a subclass of `_BaseConfig`, which is a subclass of `TrainingArguments`. The shared code in this section is what those subclasses get for free.

## What this part does

This part is the floor that all trainers stand on. It has four jobs:

- **Configuration:** `_BaseConfig` changes `TrainingArguments` defaults that TRL wants everywhere (gradient checkpointing on, `bf16` auto, `logging_steps` as int or ratio). `ModelConfig` holds the model-loading options (dtype, attention implementation, LoRA, 4/8-bit).
- **Trainer identity:** `_BaseTrainer` adds TRL's telemetry and model-card generation on top of `Trainer`.
- **Training add-ons:** callbacks that do work during training (sync the reference model, draw a progress bar, log completions, track experiments, keep a BEMA copy of the weights).
- **Shared math and plumbing:** padding, memory-efficient log-softmax and entropy, the repeating sampler used for group-based methods, the fused LM head, FLOPs/MFU accounting, PEFT and quantization helpers, and a small distributed-backend wrapper.

Input: a model, a dataset, and a config dataclass. Output: tools every trainer calls while it runs.

## File map

| Path | What it is |
| - | - |
| `trl/trainer/__init__.py` | Lazy export table for the trainer package. |
| `trl/trainer/base_config.py` | `_BaseConfig(TrainingArguments)`: TRL defaults and `%`-escape overrides. |
| `trl/trainer/base_trainer.py` | `_BaseTrainer(Trainer)`: `_tag_names`, `_name`, `_paper`, `_template_file`, `_send_telemetry()`, `create_model_card()`. |
| `trl/trainer/model_config.py` | `ModelConfig`: model path, revision, dtype, attention implementation, LoRA and bitsandbytes fields. |
| `trl/trainer/callbacks.py` | Five callbacks: `SyncRefModelCallback`, `RichProgressCallback`, `LogCompletionsCallback`, `WeaveCallback`, `BEMACallback`. |
| `trl/trainer/utils.py` | 40+ helpers. Main groups: tensor ops (`pad`, `flush_left`), losses (`selective_log_softmax`, `entropy_from_logits`, `selective_log_softmax_and_entropy`), sampling (`RepeatSampler`, `repeat_iterable_dataset`), model helpers (`create_model_from_path`, `add_fused_lm_head`, `use_adapter`, `is_adapter_zero_initialized`), logging (`print_prompt_completions_sample`, `redact_secrets`), throughput (`compute_flops_per_token`, `get_peak_flops`, `compute_mfu`). |
| `trl/distributed.py` | `DistributedBackend`: ZeRO-3 gather and FSDP v1 `summon_full_params` context managers, no-ops elsewhere. |

## How it works, step by step

### 1. `_BaseConfig`: one set of defaults for every trainer

`_BaseConfig` subclasses `TrainingArguments` and re-declares a few fields:

- `logging_steps` is typed `float` with default `10`. A value below 1 means a ratio of total steps.
- `gradient_checkpointing` defaults to `None`. In `__post_init__` TRL turns checkpointing on: from Transformers 5.23 the field is named `activation_checkpointing`; older versions use `gradient_checkpointing`. A value the user passes is kept, so Transformers can still print its deprecation warning.
- `bf16` defaults to `None` and becomes `not fp16` in `__post_init__`.
- `lr_scheduler_kwargs` is re-typed to `dict | str | None`. This works around an old Transformers dtype bug.
- `use_liger_kernel` and `torch_empty_cache_steps` are re-declared only to fix help strings that contain unescaped `%` characters. `argparse` treats `%` as a format specifier and crashes when it renders `--help`.

Every trainer config (`SFTConfig`, `DPOConfig`, ...) extends this class, so these defaults apply everywhere.

```mermaid
flowchart TD
    TA["transformers.TrainingArguments"] --> BC["_BaseConfig: logging_steps as float, checkpointing on, bf16 default"]
    BC --> SC["SFTConfig"]
    BC --> DC["DPOConfig"]
    BC --> KC["KTOConfig"]
    BC --> GC["GRPOConfig"]
    BC --> RC["RLOOConfig"]
    BC --> AGC["AsyncGRPOConfig"]
    BC --> DTC["DistillationConfig"]
    BC --> RWC["RewardConfig"]
    MC["ModelConfig: model path, dtype, LoRA, bitsandbytes"] --> TRAIN["trainer __init__"]
    SC --> TRAIN
    DC --> TRAIN
    GC --> TRAIN
    AGC --> TRAIN
```

### 2. `_BaseTrainer`: a `Trainer` with TRL names

`_BaseTrainer` is small and deliberate:

```python
class _BaseTrainer(Trainer):
    loss_is_scaled_for_ga = None
    _tag_names = []
    _name = "Base"
    _paper = {}
    _template_file = None
```

- `loss_is_scaled_for_ga` tells Transformers whether `compute_loss()` already divides by the gradient-accumulation steps. On Transformers < 5.19 the flag is emulated by setting `model_accepts_loss_kwargs = False` (and a non-None `compute_loss_func` when True).
- `_name`, `_paper`, `_tag_names`, `_template_file` describe the trainer. Subclasses set them; the model card and telemetry read them.
- `__init__` calls `super().__init__()` and then `_send_telemetry()`.

`_send_telemetry()` sends one Hugging Face Hub telemetry event from the main process only, and not in CI. It reports:
- the distributed backend (`deepspeed`, `fsdp`, `ddp`, `none`);
- the device type and GPU name;
- a bucketed world size (`1`, `2-8`, `9-64`, `65+`) so a deployment cannot be fingerprinted by its exact size;
- whether PEFT is used;
- where the dataset came from (`hub`, `files`, `memory`, `other`), derived from `train_dataset.cache_files` paths;
- the trainer name and model architecture, only when they are in an allowlist (`_TELEMETRY_TRAINERS`, `CONFIG_MAPPING`). Anything else is reported as `other`, so private class and model names never leak.

`create_model_card()` builds a README for the output folder. It collects the base model id (`get_config_model_id`), tags (including `trackio:<url>`, `hf_jobs`, `unsloth` when the config has `unsloth_version`), the W&B, Trackio and Comet URLs, and calls `generate_model_card()` from `utils.py` with the trainer's `_name`, citation, paper title/id and template.

### 3. `ModelConfig`: how a model is loaded

`ModelConfig` is one dataclass with three groups of fields:

| Group | Fields |
| - | - |
| Loading | `model_name_or_path`, `model_revision`, `dtype` (choices `auto`, `bfloat16`, `float16`, `float32`), `attn_implementation` |
| LoRA | `use_peft`, `lora_r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `lora_target_modules`, `lora_target_parameters`, `lora_modules_to_save`, `lora_task_type="CAUSAL_LM"`, `use_rslora`, `use_dora` |
| Bitsandbytes | `load_in_8bit`, `load_in_4bit`, `bnb_4bit_quant_type="nf4"`, `use_bnb_nested_quant`, `bnb_4bit_quant_storage` |

`__post_init__` rejects 8-bit and 4-bit together. It also normalizes `lora_target_modules`: a string becomes a one-item list, except when the single value is not a plain module name (for example `"all-linear"` or a regex) - then it stays a string, because PEFT reads a string as a regex or a special value.

`get_quantization_config()` and `get_peft_config()` (in `utils.py`) turn this dataclass into a `BitsAndBytesConfig` or a `LoraConfig`.

### 4. Callbacks

| Callback | Hook | What it does |
| - | - | - |
| `SyncRefModelCallback` | `on_step_end` | Every `args.ref_model_sync_steps`, moves the reference model toward the model: `target = (1 - alpha) * target + alpha * model`, with `alpha = args.ref_model_mixup_alpha`. Under ZeRO-3 it gathers all parameters first and only rank 0 writes. |
| `RichProgressCallback` | train begin, step end, prediction step | Draws a Rich progress bar and a live panel with the current status. |
| `LogCompletionsCallback` | `on_step_end` | Every `freq` (default `eval_steps`) steps, generates completions for the eval prompts, gathers them across processes, and logs a pandas table to W&B and/or Comet. |
| `WeaveCallback` | train begin/end, step end | Logs the run and metrics to Weights & Biases Weave, when installed. |
| `BEMACallback` | `on_train_begin`, `on_step_end`, `on_train_end` | Keeps a BEMA average of the weights on a separate device (see below). |

BEMA (bias-corrected exponential moving average) is the most interesting. It keeps two buffers per trainable parameter, `theta0` (the weights at the first update) and `ema`, and a full copy of the model, `running_model`, usually on CPU to avoid GPU OOM. At update steps:

```
beta  = (lag + multiplier * step) ** (-ema_power)     # EMA decay
alpha = (lag + multiplier * step) ** (-bias_power)    # bias correction
ema   = (1 - beta) * ema + beta * theta_t
running_model = ema + alpha * (theta_t - theta0)
```

`_unwrap_model()` handles DeepSpeed (`model.module` with an `engine`), FSDP (`_fsdp_wrapped_module`), DDP/DataParallel (`module`) and plain models. At the end the averaged model is saved to `<output_dir>/bema`.

### 5. Shared tensor and loss utilities

- `pad(tensors, padding_value=0, padding_side="right", pad_to_multiple_of=None)` stacks variable-length tensors into one tensor. It computes the max shape with `np.max`, optionally rounds the sequence length up to a multiple, allocates one `torch.full` output and copies each tensor into its slice. Left padding puts the slice at the end.
- `flush_left(mask, *tensors)` removes padding inside rows. It rolls each row left by its first non-zero index (`argmax` + `gather`), then cuts trailing all-zero columns. It is used when a batch mixes left-padded and right-padded rows.
- `selective_log_softmax(logits, index, temperature=1.0, row_mask=None)` returns only the log-probabilities of the chosen tokens, without building the full `(batch, seq, vocab)` log-softmax:
  - if Triton is available and `_supports_trl_loss_kernel()` accepts the tensors, it calls the fused kernel `_fused_logprob_entropy` from `trl.kernels`;
  - for float32/float64 it computes `selected_logits - logsumexp(logits)` row by row;
  - for float16/bfloat16 it loops over rows with `F.log_softmax` + `gather`, because the `logsumexp` trick is unstable in low precision.
- `entropy_from_logits(logits, chunk_size=128)` computes `-sum(p log p)` chunk by chunk over flattened rows, to keep peak memory low. It uses the same fused kernel when possible.
- `selective_log_softmax_and_entropy(...)` does both in one pass and optionally detaches the entropy from the graph.

`_supports_trl_loss_kernel()` is the gate for the fused path: CUDA or XPU device, fp16/bf16/fp32 dtype, 1-3 dimensions, last stride 1, non-empty last dim, and matching index/mask shapes, dtypes and devices.

### 6. `RepeatSampler`: repeat each example for group methods

Group methods (GRPO, RLOO, ...) need `G` completions per prompt. `RepeatSampler(data_source, mini_repeat_count, batch_size=1, repeat_count=1, shuffle=True, seed=None)` yields each index `mini_repeat_count` times in a row, then moves to the next index, for `batch_size` unique indices per batch, repeated `repeat_count` times.

With shuffle, it keeps its own `torch.Generator`. `set_epoch(epoch)` reseeds the generator and replays permutations up to `epoch`, so a resumed run sees the same order again. This matters because the dataloader built to skip trained batches starts its epoch counter at 0.

`repeat_iterable_dataset()` does the same idea for streaming datasets, which have no random access.

### 7. Model and adapter helpers

- `create_model_from_path(model_id, architecture=None, **kwargs)`: loads the config from the same revision, reads the quantization method, dequantizes MXFP4/FP8 checkpoints unless the caller passed a `quantization_config`, normalizes `dtype` strings, sets `device_map` (None on CPU/MPS, `"auto"` otherwise), picks an architecture from `config.architectures` or `config.auto_map`, loads, and works around a Transformers 5.3.0 weight-tying bug.
- `is_adapter_zero_initialized(model, adapter_name)`: True when every `lora_B`-style matrix is zero, so the adapter computes `base + 0`.
- `use_adapter(model, adapter_name)`: context manager that switches the active PEFT adapter and sets it back.
- `add_fused_lm_head(model, temperature, cast_lm_head_to_fp32, outputs)`: patches `model.forward`. With `fused_lm_head=True` it returns per-token log-probabilities (and optional entropy, mean logits, top-1 flag) instead of full logits. It projects only the positions whose label is not `-100`, in tiles. It supports `support_ids` (normalize over the sampled support) and `score_ids` (score extra tokens), and adds the MoE router auxiliary loss to `loss`. It reads model-specific logit scaling from the config (softcapping, `logit_scale`, `lm_head_multiplier`, `logits_scaling`, ...).
- `maybe_gather_lm_head_ctx(*params)`: under ZeRO-3, gathers sharded `lm_head` parameters around a fused loss. Fused losses read `lm_head.weight` directly, so ZeRO's gather hook on the module never fires.

### 8. Throughput accounting

`compute_flops_per_token(model, seq_len)` estimates training FLOPs per token for the supported model types (`_FLOPS_PER_TOKEN_MODEL_TYPES`). Weights cost 2 FLOPs per parameter per token (MoE experts are divided by their count and multiplied by `num_experts_per_tok`), and `lm_head` is added. Attention scores cost `2 * num_heads * (qk_head_dim + v_head_dim) * attended`, where `attended` counts `seq_len` for full attention and `min(seq_len, sliding_window)` for sliding-window layers. Backward is assumed to cost 2x the forward, so the total is `3 * forward`.

`get_peak_flops()` looks up the theoretical dense peak in `_PEAK_FLOPS_BY_DEVICE` (H100, H200, B200, A100, MI300X, ...). `compute_mfu()` returns `100 * flops_per_token * tokens_per_second / (peak_flops_per_device * world_size)`.

### 9. `DistributedBackend`

A small adapter built from `accelerator.state`:
- `zero_stage` comes from the DeepSpeed plugin, `fsdp_version` from the FSDP plugin.
- `gather_params(params)`: under ZeRO-3, wraps `deepspeed.zero.GatheredParameters`; otherwise a no-op.
- `summon_full_params(module, **kwargs)`: for FSDP v1, wraps `FSDP.summon_full_params`; FSDP v2 parameters are always materialized, so it is a no-op.

Trainers use it to merge adapters or generate during training without writing backend-specific code.

## Key data structures

| Class | File | Main fields / methods |
| - | - | - |
| `_BaseConfig` | `base_config.py` | `logging_steps`, `gradient_checkpointing`, `bf16`, `lr_scheduler_kwargs`, `use_liger_kernel`, `torch_empty_cache_steps` |
| `_BaseTrainer` | `base_trainer.py` | `loss_is_scaled_for_ga`, `_tag_names`, `_name`, `_paper`, `_template_file`; `_send_telemetry()`, `create_model_card()` |
| `ModelConfig` | `model_config.py` | model/revision/dtype/attn fields, LoRA fields, bitsandbytes fields |
| `SyncRefModelCallback` | `callbacks.py` | `ref_model`, `accelerator`; `sync_target_model()` |
| `BEMACallback` | `callbacks.py` | `update_freq`, `ema_power`, `bias_power`, `lag`, `update_after`, `multiplier`, `min_ema_multiplier`, `device`; `theta0_params`, `ema_params`, `running_model` |
| `RepeatSampler` | `utils.py` | `mini_repeat_count`, `batch_size`, `repeat_count`, `shuffle`, `seed`, `epoch`; `set_epoch()` |
| `DistributedBackend` | `distributed.py` | `zero_stage`, `fsdp_version`; `is_zero3`, `is_fsdp`, `gather_params()`, `summon_full_params()` |
| `FusedCausalLMOutput` | `utils.py` | output of the fused head: `loss`, `log_probs`, and optional `entropy`, `mean_logits`, `is_top1`, `score_log_probs` |

## Pseudocode

The memory-efficient log-prob path, simplified from `selective_log_softmax`:

```python
def selective_log_softmax(logits, index, temperature=1.0, row_mask=None):
    if triton_available and kernel_supports(logits, index, row_mask):
        return fused_kernel(logits, index, temperature, row_mask)
    if temperature != 1.0:
        logits = logits / temperature
    squeeze = index.ndim == logits.ndim - 1
    if squeeze:
        index = index.unsqueeze(-1)
    if logits.dtype in (torch.float32, torch.float64):
        chosen = torch.gather(logits, -1, index)
        lse = torch.stack([torch.logsumexp(row, -1) for row in logits])   # one row at a time
        out = chosen - lse.unsqueeze(-1)
    else:
        out = torch.stack([torch.log_softmax(r, -1).gather(-1, i) for r, i in zip(logits, index)])
    if squeeze:
        out = out.squeeze(-1)
    return out.masked_fill(row_mask == 0, 0.0) if row_mask is not None else out
```

The sampler, simplified from `RepeatSampler.__iter__`:

```python
def __iter__(self):
    for _ in range(self.repeat_count):
        order = torch.randperm(n, generator=self.generator).tolist() if self.shuffle else range(n)
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            for _ in range(self.mini_repeat_count):
                for i in batch:
                    yield i
```

## Knobs

| Knob | Where it is read | Meaning |
| - | - | - |
| `gradient_checkpointing` / `activation_checkpointing` | `_BaseConfig.__post_init__` | On by default in TRL. |
| `bf16`, `fp16` | `_BaseConfig.__post_init__` | `bf16` becomes `not fp16` when unset. |
| `logging_steps` | `_BaseConfig` | Int, or a float below 1 as a step ratio. |
| `dtype`, `attn_implementation`, `model_revision` | `ModelConfig` | Model loading. |
| `use_peft`, `lora_*`, `use_rslora`, `use_dora` | `ModelConfig` → `get_peft_config()` | Adapter setup. |
| `load_in_4bit`, `load_in_8bit`, `bnb_4bit_*`, `use_bnb_nested_quant` | `ModelConfig` → `get_quantization_config()` | Quantized base model. |
| `ref_model_sync_steps`, `ref_model_mixup_alpha` | `SyncRefModelCallback` | How often and how fast the reference model follows the model. |
| `BEMACallback(update_freq, ema_power, bias_power, lag, update_after, multiplier, min_ema_multiplier, device)` | constructor | BEMA schedule and buffer device. |
| `HF_HUB_DISABLE_TELEMETRY`, `HF_HUB_OFFLINE`, `CI` | `_send_telemetry()` | Telemetry is skipped. |
| `use_liger_kernel` | `_BaseConfig` | Deprecated; use `model_init_kwargs={"use_kernels": True}`. |

## How it connects

- **Up:** every trainer section (§04–§14) subclasses `_BaseTrainer` and its config subclasses `_BaseConfig`.
- **Down:** `selective_log_softmax`, `entropy_from_logits` and `add_fused_lm_head` rely on the kernels in §15. `RepeatSampler` is what makes GRPO/RLOO batches contain `G` copies of each prompt (§07, §08).
- **Sideways:** `DistributedBackend` is used wherever a trainer needs full parameters under ZeRO-3 or FSDP (adapter merging, generation with a reference model, BEMA).
- **To the scripts:** `ModelConfig` is parsed by `TrlParser` in every script (§01), and `get_peft_config()` / `get_quantization_config()` are passed to the trainer constructors.

## Not confirmed

- (not confirmed) The exact Transformers version where `loss_is_scaled_for_ga` was introduced. The code checks `< 5.19.0`, which suggests 5.19.
- (not confirmed) The full list of `FusedCausalLMOutput` fields beyond the ones named in `add_fused_lm_head`'s docstring; only the docstring and the forward patch were read here, not the whole 250-line function.
- `_PEAK_FLOPS_BY_DEVICE` covers a fixed set of accelerators. For any other device, MFU is disabled and only throughput metrics are reported.
