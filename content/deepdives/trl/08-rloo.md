# 08. RLOO: REINFORCE leave-one-out

> Scope: `trl/trainer/rloo_trainer.py`, `trl/trainer/rloo_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    D["prompt dataset"] --> S["RepeatSampler: num_generations copies per prompt"]
    S --> P["_prepare_inputs: one generation batch, buffered over steps_per_generation"]
    P --> G["_generate: tokenize, vLLM or transformers, decode"]
    G --> RW["_calculate_rewards: reward functions, weighted sum"]
    RW --> KL["optional KL penalty subtracted from the reward: beta * sum(old_logps - ref_logps)"]
    KL --> B["leave-one-out baseline: (group sum - r_i) / (n - 1)"]
    B --> A["advantage = reward - baseline, optional batch normalization"]
    A --> L["_compute_loss: sequence-level ratio, PPO clip, mean"]
    L --> OPT["optimizer step"]
```

RLOO is the simplest of the online RL trainers in TRL. Its baseline for each completion is the mean reward of the *other* completions of the same prompt, so it never needs a value network and never divides by a group standard deviation. The loss is REINFORCE with a PPO-style clip at the sequence level.

## What this part does

`RLOOTrainer` trains a language model from a reward signal:

- input: a model, reward functions, a prompt dataset, an `RLOOConfig`;
- per step: generate `num_generations` completions per prompt, score them, subtract the leave-one-out baseline, and update with a clipped sequence-level policy gradient;
- output: a trained policy plus reward, KL, entropy and clip-ratio metrics.

Compared with `GRPOTrainer` (§07):

| Aspect | RLOO | GRPO |
| - | - | - |
| Baseline | Leave-one-out mean of the group | Group mean (same, but also divides by group std by default) |
| Normalization | `normalize_advantages=False` by default | Group std always applied (unless `scale_rewards="none"`) |
| KL | Subtracted from the reward, sequence-summed, first-order estimator | Added to the per-token loss, k3 estimator |
| Ratio level | Sequence | Token or sequence |
| Loss | One clipped REINFORCE loss | Eight loss types |
| Tools / environments | No | Yes |
| Loss scaling for gradient accumulation | HF Trainer scales it (`loss_is_scaled_for_ga = False`) | The trainer scales it (`loss_is_scaled_for_ga = True`) |

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/rloo_config.py` | 721 | `RLOOConfig`: generation, vLLM, `beta`, `epsilon`, `normalize_advantages`, `reward_clip_range`, logging. |
| `trl/trainer/rloo_trainer.py` | 2,207 | `RLOOTrainer`: init, samplers, generation, rewards, advantages, loss, logging. |

Regions of the trainer:

| Region | Lines | Content |
| - | - | - |
| docstring | 123-250 | Arguments, example. |
| `__init__` | 251-1009 | Model, reference, reward funcs, vLLM, dataloaders. |
| Samplers and dataloaders | 1009-1149 | Same generation-batch layout as GRPO. |
| Log-probs | 1149-1248 | `_get_per_token_logps_and_entropies`. |
| `_prepare_inputs` | 1260-1326 | Generation cadence and buffer. |
| Rewards | 1352-1457 | `_calculate_rewards`. |
| Generation | 1457-1677 | `_tokenize_prompts`, `_generate_single_turn`, `_generate`. |
| `_generate_and_score_completions` | 1677-2036 | Assembly, reference log-probs, advantages. |
| `_compute_loss` | 2041-2113 | The clipped sequence loss. |
| `log`, `_save_checkpoint` | 2121-2207 | Logging and model card. |

## How it works, step by step

### 1. The config

`RLOOConfig` extends `_BaseConfig` with:

| Group | Fields (defaults) |
| - | - |
| Group size | `num_generations=8`, `num_generations_eval`, `generation_batch_size`, `steps_per_generation` |
| Generation | `max_completion_length`, `temperature`, `top_p`, `top_k`, `min_p`, `generation_kwargs`, `chat_template_kwargs`, `repetition_penalty`, `cache_implementation` |
| vLLM | `use_vllm`, `vllm_mode`, `vllm_model_impl`, `vllm_enable_sleep_mode`, server host/port/timeout, `vllm_tensor_parallel_size`, `vllm_gpu_memory_utilization`, `vllm_max_model_length` |
| RL | `beta=0.05`, `epsilon=0.2`, `epsilon_high`, `num_iterations=1` |
| Advantages | `normalize_advantages=False`, `reward_weights`, `reward_clip_range` |
| Reference | `sync_ref_model`, `ref_model_mixup_alpha=0.6`, `ref_model_sync_steps=512` |
| Data | `mask_truncated_completions`, `shuffle_dataset`, `pad_to_multiple_of` |
| Logging | `log_completions`, `log_multimodal`, `num_completions_to_print`, `log_unique_prompts` |

Note that `beta` defaults to 0.05 here, while GRPO defaults to 0.

### 2. `__init__`

Same skeleton as GRPO, minus the tool/environment machinery:
- load the model (seed first for PEFT), find the processing class, mirror the pad token;
- build the reference: full model when `beta != 0` and no PEFT; `"ref"` adapter or adapter-off when PEFT; `sync_ref_model` adds the sync callback;
- resolve reward functions (callables, `nn.Module` reward models, strings) and their processing classes;
- set up vLLM (`VLLMGeneration`) or the transformers backends;
- `_set_signature_columns_if_needed` keeps `prompt`, `image`, `images` when `remove_unused_columns` is on.

### 3. Sampler and buffer

Identical in structure to GRPO: `RepeatSampler` with `mini_repeat_count=num_generations` and `repeat_count=num_iterations * steps_per_generation`; the dataloader serves a generation batch; `_prepare_inputs` generates once per block and buffers the `steps_per_generation` slices. RLOO keeps the rows in their sampler order (no length sort).

### 4. Generation

`_generate(prompts)`:
1. deep-copies the prompts;
2. `_tokenize_prompts` (chat template with tools is not used here: no tools; images handled for VLMs);
3. `_generate_single_turn` with vLLM, transformers continuous batching, or `model.generate`;
4. decodes the completions (conversational prompts wrap them as an assistant message);
5. puts the colocated vLLM engine to sleep after the rollout;
6. logs completion lengths, terminated lengths, clipped ratio, token counts.

It returns `prompt_ids, completion_ids, completions` only. RLOO does not track sampling log-probs or a tool mask.

### 5. Rewards and advantages

`_generate_and_score_completions` assembles the tensors (prompt left-padded, completions right-padded), runs the policy and reference forward passes under `no_grad` to get `old_logps` and `ref_logps` (summed completion log-probs, not per-token), then:

1. `rewards_per_func = gather(_calculate_rewards(...))`.
2. Weighted sum (`reward_weights`), NaNs kept for unscorable rows.
3. Optional `reward_clip_range` clamp.
4. **KL as a reward penalty** when `beta != 0`:

```python
per_token_kl = old_per_token_logps - ref_per_token_logps   # first-order log-ratio, can be negative
kl = (per_token_kl * completion_mask).sum(-1)               # per sequence
rewards = rewards - beta * kl
```

This is the RLOO paper's estimator (`log pi - log pi_ref`), not GRPO's non-negative k3 form, and it is applied to the reward before the baseline, so the KL also shifts the baseline.

5. **Leave-one-out baseline:**

```python
scorable = ~isnan(grouped_rewards).sum(1, keepdim=True)   # (num_prompts, 1)
group_sum = nansum(grouped_rewards, 1, keepdim=True)
baselines = (group_sum - grouped_rewards) / (scorable - 1)
advantages = rewards - baselines.view(-1)
```

Each completion is compared with the average of the *other* scorable completions. A group with a single scorable completion gives `0/0 = NaN`, zeroed afterwards.

6. Optional `normalize_advantages`: batch-wide `(a - mean) / (std + 1e-4)` over the scorable subset.
7. `advantages = nan_to_num(advantages)`, then each rank keeps its slice.
8. Logging: per-function reward mean/std, global reward mean/std, fraction of zero-std groups, KL, advantages, prompts and completions.

```mermaid
flowchart TD
    R["rewards for one prompt group: r1 to rG"] --> K["optional KL penalty: rewards minus beta times kl"]
    K --> S["group sum, ignoring NaN"]
    S --> B["baseline_i = (sum - r_i) / (scorable - 1)"]
    B --> A["advantage_i = r_i - baseline_i"]
    A --> Z["nan_to_num, optional batch normalization"]
    Z --> L["sequence-level clipped PG: mean of -min(coef1 * A, coef2 * A)"]
```

### 6. The loss

`_compute_loss`:
1. One policy forward with the fused head, keeping completion logits.
2. **Sequence log-prob:** `logps = (per_token_logps * completion_mask).sum(1)`.
3. `log_ratio = logps - old_logps`; `coef_1 = exp(log_ratio)`; `coef_2 = clamp(coef_1, 1 - epsilon, 1 + epsilon_high)`.
4. `loss = mean(-min(coef_1 * A, coef_2 * A))`.
5. Optional MoE aux loss, added unscaled (HF Trainer will divide by gradient accumulation).
6. Metrics: `entropy`, `clip_ratio/low_mean`, `low_min`, `high_mean`, `high_max`, `region_mean`, `aux_loss`.

There is no entropy bonus and no entropy masking in RLOO, only entropy logging.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `RLOOConfig` | `rloo_config.py` | `num_generations`, `max_completion_length`, `beta`, `epsilon`, `epsilon_high`, `normalize_advantages`, `reward_weights`, `reward_clip_range`, `num_iterations`, `steps_per_generation`, vLLM fields |
| step batch | `rloo_trainer.py` | `prompt_ids`, `prompt_mask`, `completion_ids`, `completion_mask`, `old_logps`, `advantages`, multimodal tensors |
| `_buffered_inputs` | `rloo_trainer.py` | `steps_per_generation` slices of the last generation batch |
| `_metrics[mode]` | `rloo_trainer.py` | Lists of metric values, averaged in `log()` |

## Pseudocode

```python
def _generate_and_score_completions(self, inputs):
    prompt_ids, completion_ids, completions = self._generate(prompts)
    old_logps, ref_logps = forward(policy), forward(reference)             # no grad, summed per sequence
    rewards_per_func = gather(self._calculate_rewards(inputs, prompts, completions, completion_ids))
    rewards = weighted_sum(rewards_per_func)
    if beta:
        kl = (old_per_token_logps - ref_per_token_logps)[completion_mask].sum(-1)
        rewards = rewards - beta * gather(kl)
    g = rewards.view(-1, num_generations)
    counts = (~isnan(g)).sum(1, keepdim=True)
    baselines = (nansum(g, 1, keepdim=True) - g) / (counts - 1)
    advantages = rewards - baselines.view(-1)
    if normalize_advantages:
        advantages = (advantages - nanmean(advantages)) / (nanstd(advantages) + 1e-4)
    return dict(..., old_logps=old_logps, advantages=nan_to_num(advantages)[my_slice])

def _compute_loss(self, model, inputs):
    per_token_logps, entropies, aux_loss = per_token_logps_and_entropies(model, ...)
    logps = (per_token_logps * completion_mask).sum(1)
    ratio = exp(logps - inputs["old_logps"])
    clipped = clamp(ratio, 1 - epsilon, 1 + epsilon_high)
    loss = mean(-min(ratio * advantages, clipped * advantages))
    return loss + router_aux_loss_coef * aux_loss if aux_loss_enabled else loss
```

## Knobs

| Knob | Meaning |
| - | - |
| `num_generations` | Group size; the baseline averages the other `n-1`. |
| `beta` | KL penalty on the reward. 0.05 by default, 0 disables the reference. |
| `epsilon`, `epsilon_high` | Sequence-level clip range. |
| `normalize_advantages` | Batch normalization of the advantages (off by default). |
| `reward_weights`, `reward_clip_range` | Reward shaping. |
| `num_iterations`, `steps_per_generation` | Reuse of a generation batch. |
| `use_vllm`, `vllm_mode`, `vllm_tensor_parallel_size` | Generation backend. |
| `mask_truncated_completions` | Drop truncated completions from the loss. |
| `max_completion_length` | Generation cap. |
| `sync_ref_model`, `ref_model_sync_steps`, `ref_model_mixup_alpha` | Move the reference toward the policy. |

## How it connects

- **From §01:** the `rloo` script builds `RLOOTrainer(model, reward_funcs, args=RLOOConfig, train_dataset, ...)`.
- **From §02:** `_BaseTrainer`, `_BaseConfig`, `use_adapter`, `add_fused_lm_head`, `SyncRefModelCallback`, `loss_is_scaled_for_ga`.
- **From §03:** `apply_chat_template`, `is_conversational`.
- **From §09:** the ready-made reward functions.
- **From §10:** `VLLMGeneration` and generation helpers.
- **With §07:** same generation-batch layout and reward gathering; different baseline, KL and loss. RLOO is the minimal reference implementation, GRPO the extended one.

## Not confirmed

- (not confirmed) Why `beta` defaults to 0.05 in RLOO and 0 in GRPO. The configs do not explain the difference.
- (not confirmed) Whether the first-order KL estimator (which can be negative) was measured to be better than the k3 one in TRL's own runs. The code only cites the RLOO paper.
- The `0/0` leave-one-out case for a single scorable completion relies on `nan_to_num` afterwards. (not confirmed) There is no warning for it.
