# 07. GRPO: group relative policy optimization

> Scope: `trl/trainer/grpo_trainer.py`, `trl/trainer/grpo_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    D["prompt dataset (optionally with images, tools, environments)"] --> S["RepeatSampler: num_generations copies of each prompt, steps_per_generation x num_iterations repeats"]
    S --> DL["dataloader: generation batch = per_device_batch x steps_per_generation"]
    DL --> P["_prepare_inputs: generate once every steps_per_generation x num_iterations"]
    P --> G["_generate: chat template, vLLM or transformers or continuous batching, tool loop"]
    G --> C["completions + sampling logprobs"]
    C --> RW["_calculate_rewards: reward functions (sync, async, nn.Module reward models)"]
    RW --> N["group-normalized advantages: (r - mean_group) / (std + 1e-4)"]
    N --> B["buffer of per-step batches, ordered by completion length"]
    B --> L["_compute_loss: importance ratio, clip, entropy mask, KL, loss type"]
    L --> OPT["optimizer step"]
    OPT -->|"next generation"| P
```

GRPO is DPO's opposite half of post-training: no preference pairs, only a reward signal. It samples several completions per prompt, scores them, and uses the score relative to the other completions of the same prompt as the advantage. That group baseline replaces PPO's value network, which is why GRPO needs no critic.

## What this part does

`GRPOTrainer` runs online reinforcement learning on a language model:

- input: a model, one or more reward functions (Python callables, `nn.Module` reward models, or async functions), a prompt dataset, a `GRPOConfig`;
- per step: generate a group of completions per prompt, score them, normalize within the group, compute a clipped policy-gradient loss on the completion tokens, step;
- output: a trained policy, plus a rich set of metrics (reward per function, KL, entropy, clip ratios, completion lengths).

It is also the base for the other online trainers in the repo: `RLOOTrainer`, `AsyncGRPOTrainer`, `DAPOTrainer`-style variants all reuse its generation and scoring machinery.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/grpo_config.py` | 1,244 | `GRPOConfig`: generation, vLLM, loss type, clipping, entropy, importance sampling, logging. |
| `trl/trainer/grpo_trainer.py` | 3,837 | `GRPOTrainer`: init (model, adapters, rewards, vLLM, tools, environments), samplers, generation, scoring, loss, logging. |

The trainer is the largest single file in `trl/trainer/`. Rough shape:

| Region | Lines | Content |
| - | - | - |
| `GRPOTrainer` docstring | 152-314 | Arguments and examples. |
| `__init__` | 314-1446 | Everything is set up here: model, PEFT/ref adapter, reward funcs, vLLM, tools, environments, dataloaders. |
| Samplers and dataloaders | 1446-1585 | `get_train_dataloader`, `_get_train_sampler`, `_get_eval_sampler`, `get_eval_dataloader`. |
| Entropy and log-probs | 1585-1729 | `get_high_entropy_mask`, `_get_per_token_logps_and_entropies`. |
| `_prepare_inputs` | 1741-1815 | Generation cadence and the per-step buffer. |
| Rewards | ~1866-1975 | `_calculate_rewards`. |
| Generation | ~2010-2690 | `_tokenize_prompts`, `_generate_single_turn`, `_tool_call_loop`, `_generate`. |
| `_generate_and_score_completions` | ~2690-3250 | Assemble tensors, reference log-probs, rewards, advantages, logs. |
| `_compute_loss` | ~3470-3837 | Ratio, clipping, loss types, KL, entropy bonus, metrics. |

## How it works, step by step

### 1. The config

`GRPOConfig` extends `_BaseConfig` with a large surface. The fields that shape the algorithm:

| Group | Fields (defaults) |
| - | - |
| Group size | `num_generations=8`, `num_generations_eval`, `generation_batch_size`, `steps_per_generation` |
| Generation | `max_completion_length=512`, `temperature=1.0`, `top_p=1.0`, `top_k=-1`, `min_p`, `repetition_penalty`, `generation_kwargs`, `chat_template_kwargs`, `cache_implementation` |
| vLLM | `use_vllm=False`, `vllm_mode` (`colocate` / `server`), `vllm_model_impl`, `vllm_enable_sleep_mode`, `vllm_tensor_parallel_size`, server host/port/timeout, `vllm_gpu_memory_utilization`, `vllm_max_model_length`, `vllm_structured_outputs_regex` |
| Loss | `loss_type="dapo"`, `beta=0.0`, `epsilon=0.2`, `epsilon_high`, `delta`, `num_iterations=1` |
| Aggregation | `reward_weights`, `multi_objective_aggregation="sum_then_normalize"`, `scale_rewards="group"` |
| Importance sampling | `importance_sampling_level="token"`, `vllm_importance_sampling_correction=True`, `vllm_importance_sampling_mode`, `vllm_importance_sampling_clip_min/max`, `off_policy_mask_threshold`, `use_bias_correction_kl` |
| Entropy | `top_entropy_quantile=1.0`, `entropy_coef=0.0`, `use_adaptive_entropy`, `entropy_coef_min/max/delta`, `entropy_target` |
| Reference | `sync_ref_model`, `ref_model_mixup_alpha`, `ref_model_sync_steps` |
| Tools | `max_tool_calling_iterations` |
| Logging | `log_completions`, `log_multimodal`, `num_completions_to_print`, `log_unique_prompts`, `log_completions_hub_repo` |

The default `loss_type` is `"dapo"`, not `"grpo"`. Saying "GRPO" today means a family of losses selected by this field.

### 2. `__init__`

It is long, but the decisions are:

- **Model and reference.** The same PEFT pattern as DPO (§05): a `"ref"` adapter when the initial adapter is not zero-initialized, otherwise the adapter disabled; or a full reference model when `beta != 0` and no PEFT. When `beta == 0`, there is no reference at all.
- **Reward functions.** Each entry of `reward_funcs` can be:
  - a `str` or path: a reward model, loaded with `AutoModelForSequenceClassification` (+ tokenizer) and stored as `nn.Module`;
  - a `PreTrainedModel` or `nn.Module`: a reward model;
  - a Python callable: a custom reward function.
  Names come from the function `__name__` or the model id. `reward_weights` must match them in count.
- **Generation backend.** `use_vllm` → `VLLMGeneration` (colocate mode runs vLLM in the same process, server mode talks to an OpenAI-compatible server); `use_transformers_continuous_batching`; or plain `model.generate`. `use_vllm` and continuous batching are exclusive.
- **Tools and environments.** `tools` are callables exposed to the model as function schemas in the chat template; `environment_factory` creates objects with `reset()` and optional tools, one pool per environment.
- **Dataloaders.** `get_train_dataloader` is a copy of the HF one with `batch_size *= steps_per_generation`, because generation happens once per generation batch, not once per step.

### 3. The samplers: group and reuse

`_get_train_sampler` returns a `RepeatSampler(data_source, mini_repeat_count=num_generations, batch_size=generation_batch_size // num_generations // tp_size, repeat_count=num_iterations * steps_per_generation, shuffle, seed)`.

Two repeats at once:

1. **Mini repeat:** each prompt appears `num_generations` times consecutively, so a prompt's completions stay together for group normalization. The same seed on every rank means identical prompts land on different GPUs, and rewards are gathered globally before normalization.
2. **Repeat count:** the same generation batch is reused for `num_iterations * steps_per_generation` optimizer steps.

The docstring draws the layout:

```
                              |   GPU 0  |   GPU 1  |
                step        <-───>  num_generations=2
                                    <-───────> per_device_train_batch_size=3
grad_accum    ▲  ▲  0     0   0   1   1   2   2   <- generate once, use slice 0
    =2        ▼  |  1     3   3   4   4   5   5   <- reuse, slice 1
                 |  2     6   6   7   7   8   8   <- reuse, slice 2
steps_per_gen=4 ▼  3     9   9  10  10  11  11   <- reuse, slice 3
                    4  12  12 ...                 <- regenerate
```

### 4. `_prepare_inputs`: generate once, train many times

`_prepare_inputs(generation_batch)`:

- In training, if `self._step % (steps_per_generation * num_iterations) == 0` (or the buffer is empty after a resume), it calls `_generate_and_score_completions` once for the whole generation batch.
- It then sorts the rows by completion length within the batches that share the same optimizer step (a stable sort on `steps * (max_len + 1) + length`), splits the generation batch into `steps_per_generation` slices, trims each slice's trailing all-padding completion columns, and stores the slices in `_buffered_inputs`.
- Each step returns `_buffered_inputs[step % steps_per_generation]`.

Why the sort: rows with similar completion lengths end up in the same batch, so the trim removes most padding, and each optimizer step still sees exactly the same rows on every iteration over the buffer.

In eval, there is no buffering: `_prepare_inputs` just generates and scores.

### 5. Generation

`_generate(prompts)` → `_tokenize_prompts` + one `_generate_single_turn` (or `_tool_call_loop` when tools are involved).

`_tokenize_prompts` applies the chat template (with the tool schemas, per example when environments differ), and extracts images and multimodal fields for VLMs. Non-conversational data is tokenized directly. Several processor-specific workarounds live here (padding bugs in Qwen-VL/Gemma 3, Pixtral returning tensors for ragged prompts).

`_generate_single_turn` has three backends:

| Backend | What it does |
| - | - |
| vLLM | Syncs the weights if the step changed (`vllm_generation.sync_weights`), calls `vllm_generation.generate(prompts, images, num_generations)`, gets completion ids, per-token top-1 logprobs and the sampling mask. |
| Transformers continuous batching | `unwrapped_model.generate_batch(prompt_ids, generation_config, continuous_batching_config)`; no logprobs, no sampling mask. |
| `model.generate` | Left-pads the prompts, builds `generate_inputs`, samples with the configured generation config. |

`_tool_call_loop` alternates generation and tool execution: it parses tool calls out of the completion, runs them (sync or async), appends the results as messages, and regenerates until no tool call is emitted, `max_tool_calling_iterations` is reached, or the length limit is hit. It returns a `tool_mask` (1 on model tokens, 0 on tool output) so tool text is excluded from the loss.

After generation, `_generate_and_score_completions`... actually `_generate` itself logs completion lengths (mean/min/max, terminated lengths, clipped ratio) and tool statistics (call frequency, failure frequency), and returns `prompt_ids, completion_ids, tool_mask, completions, logprobs, sampling_mask, extra_fields, images, tool_images`.

`rollout_func` is the escape hatch: a user function replaces generation entirely and returns these fields itself.

### 6. `_generate_and_score_completions`: the assembly line

1. **Prompts, environments, tools.** Resolve each example's environment, draw an instance from the pool, reset it, append the observation to the last message. Build per-rollout sync/async tool dicts.
2. **Images.** Collect `images` / `image`, turn single images into lists, convert conversational prompts into multimodal content blocks.
3. **Generate.** Call `_generate`.
4. **Pad.** Prompt ids left-padded, completion ids right-padded, with masks; `sampling_per_token_logps` (NaN where vLLM had none), `sampling_mask` (candidate set per token, padded with -1), `tool_mask`.
5. **Truncation masking.** With `mask_truncated_completions`, completions that did not end in EOS or pad are zeroed in `completion_mask` (and `tool_mask`).
6. **`loss_mask = completion_mask * tool_mask`**, and `num_items_in_batch = sum(loss_mask)` gathered across ranks.
7. **Forward kwargs.** Multimodal fields from the processor, `token_type_ids` / `mm_token_type_ids` extended over the completion, tool-image handling, tile counts for the models that pack patches.
8. **Old and reference log-probs** (`no_grad`):
   - `old_per_token_logps` only when `gradient_accumulation_steps % (steps_per_generation * num_iterations) != 0` (generation mid-optimizer-step means the samples are off-policy; otherwise the current log-probs are the old ones);
   - `ref_per_token_logps` when `beta != 0`, from the reference model or the adapter context.
9. **Rewards.** `_calculate_rewards`.
10. **Advantages.** Two ways to combine several reward functions (`multi_objective_aggregation`):

| Mode | What it does |
| - | - |
| `sum_then_normalize` (default) | Weighted sum of the reward functions, then normalize within each prompt group: `(r - mean_group) / (std_group + 1e-4)` (with `scale_rewards="group"`; `"batch"` uses a batch-wide std; `"none"` skips the division). |
| `normalize_then_sum` | Normalize each reward function within the group first, zero constant groups, then weighted-sum and normalize again. |

Rows where every reward function returned `None` are marked NaN and their advantage is set to 0. Ranks keep only their own slice of the advantages.

11. **Logs.** Per-function mean/std reward, global reward mean/std, fraction of groups with zero std, prompts and completions (with secrets redacted), advantages, extra columns and metrics from reward functions, images.

The output dict is `prompt_ids, prompt_mask, completion_ids, completion_mask, advantages, num_items_in_batch`, plus `old_per_token_logps`, `sampling_per_token_logps`, `sampling_mask`, `ref_per_token_logps`, multimodal tensors, `tool_mask` when present.

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant G as GRPOTrainer
    participant V as vLLM or model
    participant R as reward functions
    participant M as policy model
    DL->>G: generation batch
    G->>V: _generate(prompts)
    V-->>G: completion ids, logprobs, sampling mask
    G->>M: old and reference log-probs
    M-->>G: old_per_token_logps, ref_per_token_logps
    G->>R: score prompt and completion
    R-->>G: rewards
    G->>G: group normalize, advantages
    G->>M: forward on prompt and completion
    M-->>G: per-token log-probs and entropies
    G->>G: ratios, clip, KL, masks, entropy bonus
    G-->>DL: loss for backward
```

### 7. `_compute_loss`

1. `_get_per_token_logps_and_entropies` runs the policy in micro-batches, keeping only the completion logits, and returns per-token log-probs, entropies and the MoE aux loss. It chunks the batch to limit memory, and handles the many VLM input layouts (grid-based, tile-indexed, packed...). When `sampling_mask` is present, it passes `support_ids` so the log-probs are normalized over the same candidate set vLLM sampled from.
2. **Entropy mask** (optional): `get_high_entropy_mask` gathers the entropies of all ranks, takes the `1 - top_entropy_quantile` quantile and keeps tokens above it. This is the "only train on high-entropy tokens" trick.
3. **Importance ratio:** `log_ratio = per_token_logps - old_per_token_logps`; `coef_1 = exp(log_ratio)`, either per token or per sequence (`importance_sampling_level="sequence"` sums the log-ratio over the completion and divides by its length).
4. **vLLM importance sampling** (when enabled): `ratio = exp(old_logps - sampling_logps)`, per token or per sequence, then clipped or masked into `[clip_min, clip_max]` depending on `vllm_importance_sampling_mode`.
5. **Off-policy mask** (OPSM, from the DeepSeek-V3.2 paper), when `off_policy_mask_threshold` is set: per-sequence mean forward KL `sampling_logps - per_token_logps`, keep a sequence if its advantage is ≥ 0 or its KL is ≤ threshold.
6. **Loss type:**

| `loss_type` | Per-token loss | Normalization |
| - | - | - |
| `grpo`, `sapo` | `-min(coef_1 * A, clamp(coef_1, 1-ε_low, 1+ε_high) * A)` (sapo: soft sigmoid surrogate) | per-sequence mean over tokens, then batch mean |
| `bnpo` | same clipped form | global token mean over the batch |
| `dr_grpo` | same | divide by `batch_size * max_completion_length` |
| `dapo` | same | global token mean over the generation batch (`num_items_in_batch`) |
| `luspo` | same | per-sequence sum then mean (sequence-level ratios) |
| `cispo` | `-clamp(coef_1, max=ε_high).detach() * A * per_token_logps` | global token mean |
| `vespo` | `-phi(w_seq) * A * per_token_logps` with gamma weights `φ(w) = e^λ w^k e^{-λw}` per sequence | global token mean |

`delta` optionally clamps `coef_1` from above before the first term. The `vespo` weights use `k_pos=2, λ_pos=3` for positive advantages and `k_neg=3, λ_neg=2` for negative ones by default.

7. **KL penalty** when `beta != 0`: `per_token_kl = exp(ref - cur) - (ref - cur) - 1` (a k3 estimator), optionally multiplied by `exp(log_ratio)` (`use_bias_correction_kl`), added as `beta * per_token_kl`.
8. **Masks:** off-policy mask, entropy mask, vLLM importance ratio are multiplied in.
9. **Entropy bonus** (`entropy_coef` or adaptive mode): `loss -= coef * mean(entropy over effective mask)`. In adaptive mode the coefficient moves up or down by `entropy_coef_delta` each optimizer step, depending on whether the window-global mean entropy is below or above `entropy_target`, bounded by min/max.
10. **MoE aux loss:** `loss += router_aux_loss_coef * aux_loss / grad_accum_steps`.
11. **Metrics:** `kl`, `entropy`, `clip_ratio/low_mean`, `high_mean`, `region_mean`, `low_min`, `high_max` (or `cispo_clip_ratio`), `policy_loss`, `entropy_coef`, `aux_loss`.

All losses are divided by the gradient-accumulation steps because TRL turns HF's loss auto-scaling off.

### 8. Where the "group" really enters

Only in step 10 of `_generate_and_score_completions`: the advantage is `reward - mean(rewards of the same prompt's group)`, divided by the group std. Everything after that is a PPO-style clipped ratio on the policy. The group is the baseline; the clipping is the trust region.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `GRPOConfig` | `grpo_config.py` | `num_generations`, `max_completion_length`, `beta`, `epsilon`, `epsilon_high`, `delta`, `loss_type`, `scale_rewards`, `multi_objective_aggregation`, `reward_weights`, `importance_sampling_level`, vLLM and entropy fields |
| generation batch | `grpo_trainer.py` | `prompt_ids`, `prompt_mask`, `completion_ids`, `completion_mask`, `advantages`, `num_items_in_batch`, optional `old_per_token_logps`, `sampling_per_token_logps`, `sampling_mask`, `ref_per_token_logps`, `tool_mask`, multimodal tensors |
| `RepeatSampler` | `trl/trainer/utils.py` | `mini_repeat_count`, `repeat_count`, `batch_size`, `shuffle`, `seed` |
| `_buffered_inputs` | `grpo_trainer.py` | `steps_per_generation` slices of the last generation batch |
| metrics dict | `grpo_trainer.py` | `_metrics[mode][name]` lists, flushed by `log()` |

## Pseudocode

The whole trainer, compressed:

```python
def _prepare_inputs(self, generation_batch):
    if self._step % (steps_per_generation * num_iterations) == 0 or buffer is None:
        batch = self._generate_and_score_completions(generation_batch)
        batch = sort_by_completion_length_within_optimizer_step(batch)
        buffer = [trim_padding(b) for b in split(batch, steps_per_generation)]
    return buffer[self._step % steps_per_generation]

def _generate_and_score_completions(self, inputs):
    completions, logprobs = self._generate(prompts)
    ref_logps = ref_model_or_adapter(prompt_completion_ids) if beta != 0 else None
    rewards_per_func = self._calculate_rewards(inputs, prompts, completions, completion_ids)  # gathered
    rewards = weighted_sum(rewards_per_func)
    mean_group = rewards.view(-1, num_generations).mean(1).repeat_interleave(num_generations)
    std_group  = rewards.view(-1, num_generations).std(1).repeat_interleave(num_generations)
    advantages = (rewards - mean_group) / (std_group + 1e-4)
    return dict(..., advantages=advantages[my_slice])

def _compute_loss(self, model, inputs):
    logps, entropy = per_token_logps_and_entropies(model, ...)
    ratio = exp(logps - old_logps)
    clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    per_token = -min(ratio * A, clipped * A)                  # dapo / grpo / ...
    if beta: per_token += beta * (exp(ref - logps) - (ref - logps) - 1)
    return normalize(per_token, loss_type) / grad_accum_steps
```

## Knobs

| Knob | Meaning |
| - | - |
| `num_generations` | Group size: quality of the baseline vs generation cost. |
| `max_completion_length` | Generation cap. |
| `beta` | KL anchor to the reference. 0 by default (no reference model). |
| `epsilon`, `epsilon_high` | Clip range (asymmetric when `epsilon_high` is set). |
| `delta` | Extra upper clamp on the ratio. |
| `loss_type` | `dapo` (default), `grpo`, `bnpo`, `dr_grpo`, `luspo`, `cispo`, `sapo`, `vespo`. |
| `scale_rewards` | `group`, `batch` or `none` for the advantage denominator. |
| `multi_objective_aggregation` | `sum_then_normalize` or `normalize_then_sum`. |
| `reward_weights` | Per reward function weights. |
| `num_iterations`, `steps_per_generation` | How many optimizer steps reuse one generation batch. |
| `use_vllm`, `vllm_mode`, `vllm_tensor_parallel_size` | Generation backend and its parallelism. |
| `vllm_importance_sampling_*` | Correct the train/inference mismatch of vLLM log-probs. |
| `off_policy_mask_threshold` | OPSM: drop off-policy sequences with a negative advantage. |
| `top_entropy_quantile` | Train only on the most uncertain tokens. |
| `entropy_coef`, adaptive entropy fields | Exploration bonus. |
| `max_tool_calling_iterations` | Multi-turn tool loop cap. |
| `mask_truncated_completions` | Ignore completions cut by the length limit. |

## How it connects

- **From §01:** `grpo` script builds `GRPOTrainer(model, reward_funcs, args=GRPOConfig, train_dataset, tools, environment_factory, ...)`.
- **From §02:** `_BaseTrainer`, `_BaseConfig`, `use_adapter`, `add_fused_lm_head`, `SyncRefModelCallback`, `profiling_context`.
- **From §03:** `apply_chat_template`, `is_conversational`, `prepare_multimodal_messages`.
- **From §09:** `accuracy_reward`, `format_reward`, `reasoning_reward`... are the ready-made reward functions passed as `reward_funcs`.
- **From §10:** `VLLMGeneration`, `unwrap_model_for_generation`, the generation config helpers.
- **From §11:** `AsyncGRPOTrainer` subclasses this trainer and keeps the same scoring, with asynchronous rollouts.
- **With §05/§06:** the reference-model and adapter logic is shared across the three trainers.

## Not confirmed

- (not confirmed) The exact reason `"dapo"` is the default loss type rather than `"grpo"`. The config documents each type but not the choice of default.
- (not confirmed) The precise equivalence between the `dr_grpo` normalizer and the paper's token-level definition. The code divides by `batch_size * max_completion_length`, which is a fixed denominator rather than the real token count.
- The `vespo` gamma weighting constants (`k_pos=2, λ_pos=3, k_neg=3, λ_neg=2`) are the function defaults; (not confirmed) whether they are the paper's recommended values or just the authors' working set.
