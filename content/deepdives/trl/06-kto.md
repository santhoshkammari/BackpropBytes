# 06. KTO: Kahneman-Tversky optimization

> Scope: `trl/trainer/kto_trainer.py`, `trl/trainer/kto_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    D["unpaired dataset: prompt, completion, label (True desirable / False undesirable)"] --> U{"has chosen and rejected?"}
    U -->|"yes"| UP["unpair_preference_dataset()"]
    U -->|"no"| E["add EOS if not conversational"]
    UP --> E
    E --> TK["tokenize prompt and prompt+completion, cut at the common prefix"]
    TK --> SH["shuffle the train set"]
    SH --> KL["if the loss needs KL: rotate completions by one inside each batch, add KL_completion_ids"]
    KL --> CO["DataCollatorForUnpairedPreference: input_ids + KL_input_ids + label"]
    CO --> F["policy forward: log_probs of the completion"]
    CO --> KLF["KL forward: same prompt with the previous completion"]
    F --> R["reference forward on both"]
    KLF --> R
    R --> L["loss: desirable 1 - sigmoid(beta*(lr - kl)); undesirable 1 - sigmoid(beta*(kl - lr))"]
    L --> W["weight by desirable_weight / undesirable_weight, nanmean"]
    W --> M["metrics: kl, entropy, rewards/chosen, rewards/rejected, rewards/margins, logps, logits"]
```

KTO learns from a thumbs-up or thumbs-down on each answer, without a pair. It needs one extra number that DPO does not have: an estimate of how far the policy has drifted from the reference, the KL term. The code estimates it by mixing prompts with the wrong completions inside the batch.

## What this part does

`KTOTrainer` trains on binary feedback. Each example is a prompt, a completion and a boolean label: desirable (True) or undesirable (False).

Inputs: model, `KTOConfig`, a dataset with `prompt`/`completion`/`label` (or a paired `chosen`/`rejected` dataset, unpaired on the fly), an optional reference model.
Outputs: a trained model and metrics that split the reward into desirable and undesirable parts.

Why it exists: preference pairs are expensive. A like or dislike is cheap, and KTO turns those into a DPO-like objective with a reference point that is the same for every example.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/kto_config.py` | 278 | `KTOConfig`: `loss_type`, `beta`, `desirable_weight`, `undesirable_weight`, `precompute_ref_log_probs`, `max_length`, reference sync options. |
| `trl/trainer/kto_trainer.py` (collators) | 94-499 | `DataCollatorForUnpairedPreference`, `DataCollatorForVisionUnpairedPreference`. |
| `trl/trainer/kto_trainer.py` (`KTOTrainer`) | 499-1823 | `__init__`, `_prepare_dataset`, `_get_train_sampler`, `_precompute_ref_logps`, `_compute_kl_logps`, `_compute_loss`, `evaluate`, `log`, `_save_checkpoint`. |

## How it works, step by step

### 1. The config

`KTOConfig` adds to `_BaseConfig`:

| Field | Default | Meaning |
| - | - | - |
| `learning_rate` | `1e-6` | Overridden from `TrainingArguments`. |
| `loss_type` | `"kto"` | `kto` or `apo_zero_unpaired`. |
| `beta` | `0.1` | KL strength. |
| `desirable_weight` | `1.0` | Weight of the desirable losses. |
| `undesirable_weight` | `1.0` | Weight of the undesirable losses. |
| `max_length` | `1024` | Truncation length, from the right. |
| `precompute_ref_log_probs` | `False` | Cache reference log-probs. |
| `disable_dropout` | `True` | Turn dropout off in both models. |
| `sync_ref_model` / `ref_model_sync_steps` / `ref_model_mixup_alpha` | `False` / `512` / `0.6` | TR-DPO-style reference updates. |
| `pad_to_multiple_of` | `"auto"` | Shape padding. |

### 2. `__init__`: the KL decision

The most important line is:

```python
calculate_kl = args.loss_type not in ["apo_zero_unpaired"]
```

The KTO loss needs the KL estimate. The APO unpaired variant does not. When the KL is needed:

- `train_sampling_strategy` must be `"sequential"`, because the KL completion is paired with its neighbors in a fixed-order batch. Any other strategy breaks the pairing.
- `per_device_train_batch_size` must be greater than 1, because the KL estimate rotates completions inside the batch.

`_get_train_sampler` returns a `SequentialSampler` on Transformers < 5.2.0 when the KL is needed; newer versions use the configured sampling strategy after the check.

The rest of `__init__` follows the DPO pattern: seed first, load the model, find the processing class, mirror the pad token, build the PEFT adapter (with a `"ref"` adapter when needed), disable dropout, add the fused LM head to the policy and reference, and prepare the reference model for DeepSpeed/FSDP. Vision datasets must be unpaired already (`completion` + `label`), and `precompute_ref_log_probs` is rejected for them.

### 3. Dataset preparation

`_prepare_dataset`:
1. `extract_prompt` if there is no prompt column.
2. Unpair if the dataset has `chosen` and `rejected`.
3. Add EOS for non-conversational data.
4. Tokenize prompt and prompt+completion, cut at `common_prefix_length`.
5. Drop examples whose prompt alone fills `max_length`.
6. Shuffle the train split. The sampler is sequential for the KL, so a dataset ordered by label (unpairing writes all chosen rows before all rejected ones) would give single-label batches.
7. If the KL is needed, rotate the completions by one within each batch of `per_device_train_batch_size` rows:

```
(x_1, y_1), ..., (x_n, y_n)  -->  (x_1, y_n), (x_2, y_1), ..., (x_n, y_{n-1})
```

Each prompt is paired with a completion that does not answer it. The KL estimate compares the policy and reference on those mismatched pairs.

```mermaid
flowchart LR
    subgraph B["one batch of B rows"]
        R1["x1 with y1"]
        R2["x2 with y2"]
        R3["x3 with y3"]
    end
    R1 --> K1["x1 with y3"]
    R2 --> K2["x2 with y1"]
    R3 --> K3["x3 with y2"]
    K1 --> KL["KL estimate: mean policy logp minus reference logp, clamped at 0"]
    K2 --> KL
    K3 --> KL
```

8. Count desirable and undesirable rows. If they differ and the weights are outside the recommended range (Eq. 8 of the KTO paper), it warns with the lower and upper bounds for both weights.

### 4. The KL estimate

`_compute_kl_logps(model, batch)` builds a second forward pass from `KL_input_ids` and `KL_completion_mask` (the collator produced them), with labels masked to the completion. It returns the summed completion log-probabilities, under `no_grad`.

In `_compute_loss`:

```python
kl = (KL_logps - ref_KL_logps).mean().detach()
kl = gather(kl).mean().clamp(min=0)
```

It is detached: the KL term is a constant in the loss, not a path for gradients. It is clamped at zero, because the estimate is noisy.

### 5. The loss

1. The policy runs once on the real batch (`fused_lm_head=True`), and the completion log-probs are summed per row.
2. Rows are split by `label` into `chosen_idx` and `rejected_idx`.
3. Reference log-probs come from the precomputed columns, or from a no-grad forward (adapter disabled / `"ref"` adapter / `ref_model`).
4. Per-group losses:

| `loss_type` | Desirable | Undesirable |
| - | - | - |
| `kto` | `1 - sigmoid(beta * (lr - kl))` | `1 - sigmoid(beta * (kl - lr))` |
| `apo_zero_unpaired` | `1 - sigmoid(beta * lr)` | `sigmoid(beta * lr)` |

where `lr = completion_logps - ref_completion_logps`.

5. `losses = cat(desirable_weight * chosen_losses, undesirable_weight * rejected_losses)`, and `loss = losses.nanmean()`. `nanmean` ignores empty groups.
6. The MoE auxiliary loss is added when enabled.
7. Metrics: `kl`, `entropy`, `num_tokens`, `logits/chosen`, `logits/rejected`, `rewards/chosen = beta * lr` (mean over desirable rows), `rewards/rejected`, `rewards/margins = chosen - rejected`, `logps/chosen`, `logps/rejected`. Empty groups are skipped so `accelerate.gather` never hangs on an empty tensor.

### 6. Collators

`DataCollatorForUnpairedPreference` builds, for both the normal and the KL sequence (`prefix` is `""` or `"KL_"`):
- `input_ids` = prompt + completion, truncated to `max_length`;
- `attention_mask`;
- `completion_mask` (0 on the prompt, 1 on the completion);
and it passes `label` as a tensor (Accelerate cannot concatenate non-tensors), plus `ref_logps` / `ref_KL_logps` when precomputed.

The vision collator does the same on the fly with the processor, and builds the KL sequences itself.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `KTOConfig` | `kto_config.py` | `loss_type`, `beta`, `desirable_weight`, `undesirable_weight`, `precompute_ref_log_probs`, `precompute_ref_batch_size`, `max_length`, `disable_dropout`, `sync_ref_model`, `ref_model_mixup_alpha`, `ref_model_sync_steps`, `pad_to_multiple_of` |
| `DataCollatorForUnpairedPreference` | `kto_trainer.py` | `pad_token_id`, `max_length`, `pad_to_multiple_of`; returns `input_ids`, `attention_mask`, `completion_mask`, `KL_*` versions, `label`, optional `ref_logps`, `ref_KL_logps` |
| `KTOTrainer` | `kto_trainer.py` | `beta`, `loss_type`, `desirable_weight`, `undesirable_weight`, `calculate_KL`, `precompute_ref_logps`, `ref_model`, `_metrics`, `_total_train_tokens`, `_tp_size` |

## Pseudocode

The KL estimate and the loss, simplified:

```python
# in the dataset: rotate completions inside each batch of size B
KL_completion_ids[i] = completion_ids[i - 1]      # cyclic, batched by B

# in _compute_loss
kl_logps     = completion_logps(model, KL_input_ids, KL_completion_mask)       # no grad
ref_kl_logps = completion_logps(reference, KL_input_ids, KL_completion_mask)   # no grad
kl = (kl_logps - ref_kl_logps).mean().detach().clamp(min=0)

logps     = completion_logps(model, input_ids, completion_mask)
ref_logps = completion_logps(reference, input_ids, completion_mask)
lr = logps - ref_logps

desirable   = 1 - sigmoid(beta * (lr[label] - kl))
undesirable = 1 - sigmoid(beta * (kl - lr[~label]))
loss = nanmean(cat(desirable_weight * desirable, undesirable_weight * undesirable))
```

## Knobs

| Knob | Meaning |
| - | - |
| `loss_type` | `kto` (needs the KL) or `apo_zero_unpaired` (no KL). |
| `beta` | KL strength in the sigmoid. |
| `desirable_weight`, `undesirable_weight` | Balance the two groups. The paper's Eq. 8 gives the useful range. |
| `precompute_ref_log_probs`, `precompute_ref_batch_size` | Cache the reference and free it during training. |
| `max_length` | Truncates from the right. |
| `disable_dropout` | Off by default in both models. |
| `sync_ref_model`, `ref_model_sync_steps`, `ref_model_mixup_alpha` | Move the reference toward the policy. |
| `train_sampling_strategy` | Must be `sequential` when the KL is computed. |
| `per_device_train_batch_size` | Must be > 1 when the KL is computed. |

## How it connects

- **From §01:** the `kto` script parses `KTOConfig`, `ModelConfig`, `ScriptArguments`, `DatasetMixtureConfig`.
- **From §02:** `_BaseTrainer`, `_BaseConfig`, `add_fused_lm_head`, `use_adapter`, `SyncRefModelCallback`.
- **From §03:** `extract_prompt`, `maybe_unpair_preference_dataset` / `unpair_preference_dataset`, `common_prefix_length`.
- **With §05:** the same reference-model choices (separate model, PEFT adapter off or `"ref"` adapter, precompute).
- **To §15:** the fused head provides the per-token log-probs.

## Not confirmed

- (not confirmed) The exact Transformers version from which the sampler can be non-sequential with the KL; the code only special-cases `< 5.2.0`.
- (not confirmed) Whether the KL rotation across gradient-accumulation micro-batches matches the paper exactly. The rotation is applied per batch of `per_device_train_batch_size` in the dataset map.
- The `nanmean` over a batch with only one label group returns the other group's mean. (not confirmed) That this is the intended behavior for tiny batches; the weights warning covers the imbalance case.
