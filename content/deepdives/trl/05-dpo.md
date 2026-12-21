# 05. DPO: direct preference optimization

> Scope: `trl/trainer/dpo_trainer.py`, `trl/trainer/dpo_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    D["preference dataset: prompt, chosen, rejected"] --> P["_prepare_dataset(): extract_prompt, add EOS, tokenize"]
    P --> C["prompt_ids, chosen_ids, rejected_ids"]
    C --> CO["DataCollatorForPreference: rows = chosen + rejected, completion_mask"]
    CO --> F["policy forward: fused LM head, log_probs"]
    CO --> R{"reference log-probs from?"}
    R -->|"ref_model"| RM["separate frozen model forward"]
    R -->|"PEFT"| PA["adapter off, or the frozen 'ref' adapter"]
    R -->|"precompute_ref_log_probs"| PC["ref log-probs cached on disk before training"]
    F --> LR["chosen_logps, rejected_logps"]
    RM --> LR2["ref_chosen_logps, ref_rejected_logps"]
    PA --> LR2
    PC --> LR2
    LR --> DELTA["delta_score = chosen - rejected log-ratio"]
    LR2 --> DELTA
    DELTA --> L["loss types: sigmoid, hinge, ipo, exo_pair, nca_pair, robust, bco_pair, sppo_hard, aot, aot_unpaired, apo_zero, apo_down, discopop, sft, sigmoid_norm, udpo"]
    L --> M["metrics: rewards/chosen, rewards/rejected, rewards/accuracies, rewards/margins, logps, logits, entropy, mean_token_accuracy"]
```

DPO trains a model to prefer `chosen` completions over `rejected` ones, using a frozen reference model as an anchor. The trainer is the most feature-dense of TRL: 16 loss functions, four sources of reference log-probabilities, and several reference-model alternatives.

## What this part does

Given a preference dataset (`prompt`, `chosen`, `rejected`), `DPOTrainer`:
- tokenizes each triple separately (prompt, prompt+chosen, prompt+rejected) and cuts at the common prefix;
- runs the policy on chosen and rejected rows, and the reference model on the same rows;
- turns the log-probability differences into a scalar loss;
- logs reward and accuracy metrics that describe the preference margin.

Input: a model (or model id), an optional `ref_model`, a `DPOConfig`, a preference dataset.
Output: a trained model, plus per-step metrics.

The key idea from the code: a DPO "reward" is `beta * (log pi(y|x) - log pi_ref(y|x))`. Every loss is a function of the difference between the chosen and rejected rewards.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/dpo_config.py` | 402 | `DPOConfig`: loss types, reference-model options, length weighting, f-divergence, beta. |
| `trl/trainer/dpo_trainer.py` (collator) | 94-444 | `DataCollatorForPreference`, `DataCollatorForVisionPreference`. |
| `trl/trainer/dpo_trainer.py` (`DPOTrainer`) | 444-1895 | `__init__`, `_prepare_dataset`, `_precompute_ref_logps`, `compute_ref_log_probs`, `_compute_loss`, `evaluate`, `compute_loss`, `training_step`, `log`, `prediction_step`, `_save_checkpoint`. |

## How it works, step by step

### 1. The config

`DPOConfig` extends `_BaseConfig` with:

| Group | Fields (defaults) |
| - | - |
| Model | `model_init_kwargs`, `trust_remote_code`, `router_aux_loss_coef`, `disable_dropout=True`, `learning_rate=1e-6` |
| Data | `dataset_num_proc`, `max_length=1024`, `truncation_mode="keep_start"`, `padding_free` (disabled for now), `pad_to_multiple_of="auto"` |
| Reference | `precompute_ref_log_probs=False`, `precompute_ref_batch_size`, `sync_ref_model=False`, `ref_model_mixup_alpha=0.6`, `ref_model_sync_steps=512` |
| Loss | `loss_type=["sigmoid"]`, `loss_weights`, `ld_alpha`, `f_divergence_type="reverse_kl"`, `f_alpha_divergence_coef=0.5`, `label_smoothing=0.0`, `beta=0.1`, `use_weighting=False`, `discopop_tau=0.05` |
| Other | `activation_offloading`, `pad_token` (deprecated) |

`__post_init__` normalizes `loss_type` to a list, checks that `loss_weights` has one weight per loss, and resolves `pad_to_multiple_of`.

### 2. `__init__`: the reference model has four shapes

The single hard question of DPO is "where does the reference distribution come from?". The code supports four answers:

| Setup | How the reference is obtained | Cost |
| - | - | - |
| `ref_model` given | That model, frozen. It must not be the same object as `model`, and it cannot be a `PeftModel`. | One extra full model in memory |
| No `ref_model`, no PEFT | A copy of the model loaded from the same path (`create_model_from_path`), with the policy's dtype and attention implementation. | One extra full model |
| PEFT | The adapter is disabled (initial adapter), or a second frozen adapter named `"ref"` is used when the initial one is not zero-initialized (pretrained, PiSSA, OLoRA, ...). | Nearly free |
| `precompute_ref_log_probs=True` | Reference log-probabilities are computed once and cached on disk. The reference model is not kept during training. | One pass over the dataset before training |

```mermaid
flowchart TD
    Q{"ref_model given?"} -->|"yes"| A["use it frozen: one extra full model"]
    Q -->|"no"| P{"PEFT adapter?"}
    P -->|"yes"| B["disable the adapter, or use a frozen ref adapter"]
    P -->|"no"| C{"precompute_ref_log_probs?"}
    C -->|"yes"| D["compute the reference log-probs once, cache them, keep no model"]
    C -->|"no"| E["load a copy of the model from the same path"]
```

The `"ref"` adapter is created in `__init__`: it copies the `default` config (`init_lora_weights=True`, to avoid re-splitting base weights for PiSSA/OLoRA) and copies every `.default.` parameter into `.ref.`. On PEFT < 0.20 with `target_parameters`, it warns and falls back to disabling the adapter.

Other decisions in `__init__`:
- The model is loaded with `set_seed` first (PEFT random init), `device_map=None` for distributed runs.
- `pad_token` defaults to the EOS token and is mirrored onto the model and generation config.
- `disable_dropout_in_model()` is applied to the policy and the reference.
- The fused LM head is added to both models. The policy asks for `log_probs`, `entropy`, `mean_logits`, `is_top1`, plus `log_sum_sq_probs` when `use_weighting` is on.
- `sync_ref_model` is rejected with PEFT and with precomputed reference log-probs, since the reference moves during training. Otherwise a `SyncRefModelCallback` is added.
- Precomputed reference log-probs are stored in a cache file whose fingerprint mixes the dataset fingerprint and a hash of the reference weights (`hash_module`, taken before sharding).

### 3. Preparing the dataset

`_prepare_dataset`:
1. If there is no `prompt` column, `extract_prompt` splits the common start of chosen and rejected.
2. For non-conversational data, append the EOS token to chosen and rejected.
3. Tokenize: prompt alone (with generation prompt when conversational), prompt+chosen, prompt+rejected. Cut at `min(common_prefix_length(prompt, chosen), common_prefix_length(prompt, rejected))`. Warn once if the prompt is not a prefix.
4. Drop examples whose prompt alone fills `max_length` with `keep_start` truncation: the completion would be fully cut and the example has no signal.

The collator then builds one batch with `chosen` rows first, then `rejected` rows (`prompt_chosen_ids + prompt_rejected_ids`), each with a `completion_mask` (0 on the prompt, 1 on the completion), padded. The loss later chunks the batch in two halves.

### 4. Precomputing reference log-probs

`_precompute_ref_logps(dataset, name, batch_size)`:
- reject streaming datasets;
- fingerprint = hash(dataset fingerprint, reference weights hash), broadcast from rank 0;
- if the cache file exists, load it and concatenate it as extra columns;
- else run the reference over the dataset with the collator, gather chosen/rejected log-probs to the main process, and `dataset.map(...)` them into the cache.

Under DeepSpeed, the model may still be sharded or on CPU at this point, so an inference engine (`prepare_deepspeed`) is built once and reused.

### 5. The loss

`_compute_loss(model, inputs, return_outputs)`:

1. Remove non-model keys (`completion_mask`, `ref_chosen_logps`, `ref_rejected_logps`), set `use_cache=False`.
2. `labels = input_ids.masked_fill(completion_mask == 0, -100)`, then one policy forward with `fused_lm_head=True`.
3. Keep `per_token_logps[:, -seq_len:]` (prompt-learning PEFT prepends virtual tokens), sum over the completion:
   - `logps = sum(per_token_logps)` normally;
   - with `ld_alpha`, sum the tokens shared by chosen and rejected with weight 1 and the extra "verbose" tail with weight `ld_alpha`.
4. `chosen_logps, rejected_logps = logps.chunk(2)`.
5. Reference log-probs: precomputed columns, or one no-grad forward with the right adapter context.
6. Log-ratios: `chosen_logratios = chosen_logps - ref_chosen_logps`, same for rejected.
7. The f-divergence transform maps a log-ratio `t` to a score:
   - `reverse_kl`: `t` (standard DPO);
   - `forward_kl`: `1 - exp(-t)`;
   - `js_divergence`: `log 2 + logsigmoid(t)`;
   - `alpha_divergence`: `(exp((α-1)t) - 1)/(α-1)`, clamped for fp16/bf16 and falling back to `t` when α≈1.
8. `delta_score = chosen_scores - rejected_scores`.
9. For each loss type (weighted by `loss_weights`):

| Loss | Formula in the code |
| - | - |
| `sigmoid` | `-logsigmoid(beta * delta)` |
| `hinge` | `relu(1 - beta * delta)` |
| `ipo` | `(avg_chosen - avg_rejected - 1/(2 beta))^2`, averages over completion tokens |
| `exo_pair` | Binary-label KL with label smoothing: `q*log(q/p) + (1-q)*log((1-q)/(1-p))` |
| `nca_pair` | `-logsigmoid(beta*c) - 0.5*logsigmoid(-beta*c) - 0.5*logsigmoid(-beta*r)` |
| `robust` | `((1-eps)*(-logsigmoid(beta*delta)) - eps*(-logsigmoid(-beta*delta)))/(1-2eps)` |
| `bco_pair` | `-logsigmoid(beta*c) - logsigmoid(-beta*r)` |
| `sppo_hard` | `(c - 0.5/beta)^2 + (r + 0.5/beta)^2` on raw log-ratios |
| `aot` | Sorted `(policy - reference)` pair log-ratio difference, logistic with label smoothing |
| `aot_unpaired` | Sorted chosen minus sorted rejected log-ratios, same logistic form |
| `apo_zero` | `(1 - sigmoid(beta*c)) + sigmoid(beta*r)` |
| `apo_down` | `sigmoid(beta*c) + (1 - sigmoid(beta*(c-r)))` |
| `discopop` | Blend of `-logsigmoid(z)` and `exp(-z)`, `z = beta*delta`, mixed by `sigmoid(z/tau)` |
| `sft` | `-mean(chosen per-token logps)` |
| `sigmoid_norm` | `-logsigmoid(beta * (avg_chosen - avg_rejected))` |
| `udpo` | `-alpha * logaddexp(logsigmoid(z), log(a) + logsigmoid(-z))`, `a = eps/(1-eps)`, `alpha = (1+sqrt(a))/(1-sqrt(a))` |

10. With `use_weighting` (WPO), the per-pair loss is multiplied by `exp(mean_logps_chosen) * exp(mean_logps_rejected)`, where `mean_logps` use `log_sum_sq_probs` (the second moment of the log-probabilities).
11. Add the MoE auxiliary loss when enabled.
12. Metrics: `entropy`, `num_tokens`, `logits/chosen`, `logits/rejected`, `mean_token_accuracy` (top-1 on chosen tokens), `rewards/chosen = beta*chosen_logratios`, `rewards/rejected`, `rewards/accuracies = mean(chosen_reward > rejected_reward)`, `rewards/margins`, `logps/chosen`, `logps/rejected`. All are gathered across ranks.

`compute_loss()` wraps `_compute_loss` and handles `return_outputs`. `evaluate()` prepares a dataset passed at call time the same way as in `__init__`. `_save_checkpoint()` writes a model card first.

### 6. Vision preference

`DataCollatorForVisionPreference` does the image processing on the fly for `chosen`/`rejected` with images, and `precompute_ref_log_probs` is rejected for vision datasets. Packing is not available in DPO, and `padding_free=True` currently warns and falls back to standard padding.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `DPOConfig` | `dpo_config.py` | `beta`, `loss_type`, `loss_weights`, `ld_alpha`, `f_divergence_type`, `f_alpha_divergence_coef`, `label_smoothing`, `use_weighting`, `discopop_tau`, `precompute_ref_log_probs`, `precompute_ref_batch_size`, `sync_ref_model`, `ref_model_mixup_alpha`, `ref_model_sync_steps`, `disable_dropout`, `max_length`, `truncation_mode`, `padding_free`, `pad_to_multiple_of` |
| `DataCollatorForPreference` | `dpo_trainer.py` | `pad_token_id`, `max_length`, `truncation_mode`, `pad_to_multiple_of`; returns `input_ids`, `attention_mask`, `completion_mask`, optional `ref_chosen_logps`/`ref_rejected_logps` |
| `DataCollatorForVisionPreference` | `dpo_trainer.py` | `processor`, `max_length`, `pad_to_multiple_of` |
| `DPOTrainer` | `dpo_trainer.py` | `beta`, `loss_types`, `loss_weights`, `ld_alpha`, `f_divergence_type`, `label_smoothing`, `use_weighting`, `precompute_ref_logps`, `ref_model`, `padding_free`, `_metrics`, `_total_train_tokens`, `_tp_size`, `_precompute_model_hash`, `_precompute_engine` |

## Pseudocode

The core of the loss, simplified:

```python
def dpo_loss(self, inputs):
    labels = inputs["input_ids"].masked_fill(inputs["completion_mask"] == 0, -100)
    out = model(**inputs, labels=labels, fused_lm_head=True)
    tok = out.log_probs[:, -completion_len:]                 # drop prepended virtual tokens
    logps = tok.sum(1)                                        # or ld_alpha-weighted sum
    chosen, rejected = logps.chunk(2)
    ref_chosen, ref_rejected = reference_logps(inputs)         # precomputed / adapter / ref_model
    c, r = chosen - ref_chosen, rejected - ref_rejected
    delta = f_score(c) - f_score(r)                            # f-divergence, identity by default
    loss = sum(weight * loss_fn(beta * delta) for loss_fn, weight in zip(losses, weights)).mean()
    return loss
```

Choosing the reference source, simplified from `__init__`:

```python
if ref_model is None:
    if peft_model or (precompute_ref_log_probs and not fsdp):
        self.ref_model = None            # adapter off / "ref" adapter / cached logps
    else:
        self.ref_model = load_a_copy_of_the_policy()
else:
    self.ref_model = ref_model
```

## Knobs

| Knob | Meaning |
| - | - |
| `beta` | KL anchor strength. Higher means closer to the reference. It is τ for IPO. |
| `loss_type`, `loss_weights` | One loss or a weighted mix (e.g. MPO). |
| `f_divergence_type` | `reverse_kl`, `forward_kl`, `js_divergence`, `alpha_divergence`. |
| `label_smoothing` | Robust DPO / UDPO flip probability, EXO epsilon. |
| `ld_alpha` | Weight of the verbose tail tokens (LD-DPO). |
| `precompute_ref_log_probs`, `precompute_ref_batch_size` | Cache the reference and free its memory. |
| `sync_ref_model`, `ref_model_sync_steps`, `ref_model_mixup_alpha` | TR-DPO reference updates. Not with PEFT or precompute. |
| `disable_dropout` | Turn off dropout in both models. |
| `max_length`, `truncation_mode` | Sequence limits. |
| `padding_free`, `pad_to_multiple_of` | Batch layout (`padding_free` currently disabled). |

## How it connects

- **From §01:** the `dpo` script builds `DPOTrainer(model=..., args=DPOConfig, train_dataset=..., quantization_config=..., peft_config=...)`.
- **From §02:** `_BaseTrainer`, `_BaseConfig`, `disable_dropout_in_model`, `add_fused_lm_head`, `use_adapter`, `is_adapter_zero_initialized`, `hash_module`, and `SyncRefModelCallback`.
- **From §03:** `extract_prompt`, `common_prefix_length`, `_tokenize`.
- **To §15:** the fused LM head and log-probability kernels do the heavy math.
- **To §14:** `CPOTrainer`, `ORPOTrainer` and `OnlineDPOTrainer` reuse the same preference idea with other losses and data shapes.

## Not confirmed

- (not confirmed) The exact semantics of `log_sum_sq_probs` beyond its use in WPO weighting. It is one of the fused-head outputs.
- (not confirmed) Whether every loss type has been validated against its paper. The code cites paper equations in comments; this guide only read them.
- `padding_free` is currently disabled with a warning. (not confirmed) When it will return.
