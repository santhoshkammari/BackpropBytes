# 11. Async GRPO: rollout workers, tree packing and environments

> Scope: `trl/trainer/async_grpo_trainer.py`, `trl/trainer/async_grpo_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    subgraph WORKER["rollout worker (spawned child process, no GPU)"]
        LOOP["AsyncRolloutLoop: pull prompt, reset environment, chat template"]
        GEN["generate via vLLM server (HTTP), tool loop"]
        SCORE["score group: reward funcs + environment get_reward"]
        ADV["compute_advantages: standardize within the group"]
        LOOP --> GEN --> SCORE --> ADV --> Q
    end
    Q["mp.Queue: RolloutSample or dropped group id"]
    subgraph TRAIN["trainer process (GPU)"]
        RQD["RolloutQueueDataset: drop stale samples, count tokens"]
        TBB["TokenBudgetBatcher: pack samples into per-rank tree rows"]
        COL["DataCollatorForRollout: trie to flat tensors, position ids, segment ids"]
        LOSS["compute_loss: tree attention, fused head, token-level IS, clipped or score-centered loss"]
        SYNC["_sync_weight: push adapter or merged weights to vLLM"]
    end
    Q --> RQD --> TBB --> COL --> LOSS --> SYNC -->|"model_version + 1"| LOOP
```

Async GRPO decouples generation from training. A rollout worker keeps generating and scoring groups in a separate process while the trainer consumes the samples, so the GPU never waits for a slow rollout (a tool call, a web request, a long completion). The price is staleness: a sample may come from a slightly older policy, which the trainer tracks with a model version and bounds with `max_staleness`.

## What this part does

`AsyncGRPOTrainer` is a fully asynchronous GRPO:

- a spawn-based rollout worker (`AsyncRolloutLoop`) generates and scores completions, talking to an external vLLM server;
- samples flow through an `mp.Queue` into the trainer;
- the trainer packs many variable-length sequences into one forward per rank using a prefix trie and tree attention (unique tokens are forwarded once);
- weights are pushed to vLLM periodically (`weight_sync_steps`), by LoRA adapter reload or merged NCCL transfer.

Input: a model, reward functions (or environments that own the reward), a conversational prompt dataset, `AsyncGRPOConfig`.
Output: a trained policy. This is the production-shaped trainer: it is built for long, tool-heavy, environment-driven rollouts.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/async_grpo_config.py` | 468 | `AsyncGRPOConfig`: vLLM server, `token_budget`, staleness, sync interval, score centering, IS clip bounds. |
| `trl/trainer/async_grpo_trainer.py` | 4,422 | Everything: data structures, rollout loop, worker, datasets, batcher, collator, trainer, weight sync. |

Major regions of the trainer file:

| Region | Lines | Content |
| - | - | - |
| `TreeRow` | 132-663 | The prefix trie of one rank's forward, with tree-attention metadata. |
| `TurnRecord`, `TrainingSequence`, `_SampleBuilder` | 663-834 | Per-turn and per-sequence records, and the builder that turns a rollout into training sequences. |
| `Rollout`, `RolloutGroup`, `RolloutSample` | 834-1032 | The rollout data model. |
| `AsyncRolloutLoop` | 1032-2229 | Prompt iteration, generation, tool loop, reward scoring, advantages, metrics, buffering. |
| `AsyncRolloutWorker` | 2229-2413 | Parent-side process controller (start/stop/health, shared queue and version). |
| Callbacks | 2420-2549 | Step interval, metrics, optimizer timing, train begin, epoch stop. |
| `RolloutQueueDataset` | 2549-2680 | Queue consumer: staleness drop, token accounting, trace logging. |
| `TokenBudgetBatcher` | 2680-2767 | Packs samples into `num_processes` rows under a token budget. |
| `DataCollatorForRollout` | 2775-3167 | Trie packing to flat tensors: `input_ids`, `position_ids`, `shift_labels`, `token_index`, `segment_id`, sampling masks. |
| `AsyncGRPOTrainer` | 3167-4422 | `__init__`, dataloader, `compute_loss`, `training_step`, metrics, weight sync, checkpointing. |

## How it works, step by step

### 1. The data model

- **`Rollout`**: one prompt and its generations.
- **`RolloutGroup`**: the `num_generations` rollouts of one prompt, with `rewards`, `model_version`, `group_id`, tool counts.
- **`RolloutSample`**: one training row: `input_ids`, `completion_mask`, `old_log_probs`, `sampling_mask` + counts, `sampler_ids` / `sampler_log_probs` (the vLLM sampler's top-k), `advantage`, `model_version`, `group_id`, metrics.
- **`TrainingSequence` / `TurnRecord`**: a rollout can span several training sequences (a fork after a tool call); each turn records its tokens and mask, and `_SampleBuilder` assembles them.
- **`TreeRow`**: the prefix trie of one DP rank's micro-batch, stored as chains of tokens. A node is keyed on its token and the next one, so a branch costs one extra token, and each sample ends on a leaf. The trie lets the row share a prompt (and a forked conversation) across samples: the decoder forwards unique tokens only, and tree attention gives each segment the K/V of its own root-to-segment path.

### 2. Rollout loop (child process)

`AsyncRolloutLoop` runs in a spawned process with `CUDA_VISIBLE_DEVICES=""`. It:

1. iterates prompts (repeating/shuffling with epoch bookkeeping, filtering);
2. for each prompt, resets its environment, applies the chat template with the environment's tools, and starts a rollout;
3. generates with the vLLM server, runs the tool loop (sync or async tools, `max_tool_calling_iterations`), recording each turn;
4. when the group is complete, scores it: `_calculate_rewards` (reward functions, plus `get_reward` from the environment when present), NaN for unscored rows, then `compute_advantages`;
5. pushes `RolloutSample`s (or the group id when it is dropped) into the shared queue.

`compute_advantages` (default):

```python
scored = rewards[~isnan(rewards)]
advantages = zeros_like(rewards)
advantages[~isnan(rewards)] = (scored - scored.mean()) / (scored.std() + 1e-8)
```

A group whose rewards are all equal is dropped entirely: it carries no learning signal. Metrics are accumulated as rates and logged.

Because the child is spawned, every reward function, tool and environment factory must be picklable: module-level functions, `functools.partial` or callable instances, never lambdas or closures.

The worker also reads the current `model_version` and asks the server for the matching adapter (LoRA sync) or uses the latest merged weights.

### 3. The queue and staleness

`RolloutQueueDataset.__iter__`:

- blocks on the queue (or drains what is available);
- orders pending samples by `(model_version, arrival sequence)`;
- drops a sample if `current_version - sample.model_version > max_staleness`;
- updates the token allowance (`consumed_tokens + lookahead_tokens`) so generation is held back when the trainer lags;
- records `rollout/queue_size`, `sample/time_in_queue_s`, `sample/staleness_mean/max`, and yields dicts.

This is the backpressure loop: generation is faster than training, but the queue is bounded by how many tokens the trainer consumes in `max(max_staleness, 1)` steps.

```mermaid
flowchart LR
    subgraph P1["rollout child process, no GPU"]
        RL["AsyncRolloutLoop: generate, tools, score"]
    end
    subgraph P2["vLLM server"]
        VS["weights, KV cache, LoRA adapters"]
    end
    subgraph P3["trainer process"]
        Q["RolloutQueueDataset"]
        TB["TokenBudgetBatcher: tree rows"]
        DC["DataCollatorForRollout"]
        CL["compute_loss"]
    end
    RL -->|"prompts"| VS
    VS -->|"completions"| RL
    RL -->|"RolloutSample"| Q
    Q -->|"staleness check, token allowance"| TB
    TB --> DC --> CL
    CL -->|"weight sync every N steps"| VS
```

### 4. Packing: `TokenBudgetBatcher`

Keeps one `TreeRow` per DP rank and pulls samples one at a time:

- a sample goes first to a row that already holds its `group_id` (its prompt is there, so it costs little);
- otherwise to the least loaded row it fits in;
- `fits` checks unique tokens ≤ `token_budget` and trained tokens ≤ `token_budget`;
- when no row has room, the micro-batch is emitted and a fresh set of rows starts;
- a sample longer than the budget is dropped with a warning.

`token_budget` defaults to the vLLM server's `max_model_len`. The result: dynamic batch size, bounded peak memory, balanced rows (no rank straggles in the all-reduce).

### 5. Collation: `DataCollatorForRollout`

It packs the rows' tries into flat tensors and computes:

- `input_ids`, `position_ids` (depth in the trie), `attention_mask`;
- `shift_labels` (next-token labels, per node);
- `token_index` (a flat index into the forwarded tokens for every trained token, -1 otherwise);
- `segment_id` (which completion a token belongs to);
- `sampling_mask` + counts, `sampler_ids`, `sampler_log_probs`, `old_log_probs`, `advantages`;
- the tree-attention metadata consumed by `unpad_tree(inputs)`.

It also logs packing metrics (raw tokens vs unique tokens) on rank 0.

### 6. Loss: `compute_loss`

The forward is one flat row per rank, with the tree attention structure and `fused_lm_head=True`:

```python
outputs = model(input_ids=flat, position_ids=pos, shift_labels=labels,
                support_ids=sampling_mask, score_ids=sampler_ids if score_centering else None,
                fused_lm_head=True, use_cache=False, **unpad_tree(inputs))
log_probs = outputs.log_probs.flatten()[token_index]
ratio = exp(log_probs - old_log_probs)
```

Then one of two objectives:

| Mode | What it does |
| - | - |
| clipped (default without score centering) | PPO-style `-min(ratio*A, clamp(ratio, 1-ε, 1+ε_high)*A)`, with tokens whose ratio falls outside `[clip_min, clip_max]` dropped (`is_masked`) |
| score centering (`score_centering=True`, the default) | `-A * (w * logp - correction)`, where `w` is the masked ratio and `correction` is the expectation of the sampler's score over its reported top-k distribution, restricted to the IS band with a tail-mass term. A constant advantage no longer pulls the policy toward the sampler. |

`loss = per_token_loss.sum() / (num_items_in_batch / num_processes)`, where `num_items_in_batch` is the window's trained tokens, so every token weighs the same across micro-batches and ranks. MoE aux loss is added, scaled by gradient accumulation.

Metrics: IS ratio min/mean/max, sampling log-prob difference, entropy, clip ratios, masked fraction, sampler mass, aux loss, and packing/token accounting.

### 7. Weight sync

Every `weight_sync_steps`:

- **merged** (no LoRA, or LoRA not enabled on the server): pause vLLM, `weight_transfer.send_weights(_streaming_iter())` over NCCL (FSDP/DeepSpeed aware), resume. All ranks participate in the collectives.
- **LoRA**: save the adapter under a fresh name `{lora_name}-v{N}`, `load_lora_adapter` on the server, unload the one older than `max_staleness + 1`, delete its directory. A fresh name is required because vLLM keys its prefix cache on the adapter name and `load_inplace` re-reads the adapter on every request.

After the sync, `model_version += 1` and the rollout worker sees it.

### 8. Environments

`environment_factory` is a callable (or a dict of named factories). An environment:

- `reset(**kwargs) -> str | None`: resets state; a returned string is appended to the last user message;
- any public method: exposed to the model as a tool;
- `get_reward() -> float | None`: optional; when present, the environment owns a reward source, and `reward_funcs` becomes optional.

In the sync trainer (`GRPOTrainer`) environments are instances in the training process; here they live in the rollout child, so they must be picklable and CPU-only.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `AsyncGRPOConfig` | `async_grpo_config.py` | `num_generations`, `max_completion_length`, `epsilon`, `epsilon_high`, `score_centering=True`, `vllm_importance_sampling_clip_min=0.5`, `clip_max=5.0`, `num_sampler_logprobs=8`, `token_budget`, `max_concurrent_rollouts=512`, `max_staleness=4`, `weight_sync_steps=1`, `rollout_worker_timeout=300`, vLLM server URL/timeout |
| `TreeRow` | `async_grpo_trainer.py` | `samples`, `sample_ends`, `tokens`, `chain_offsets`, `chain_parents`, `chain_depths`, `groups`, `trained`, `load` |
| `RolloutSample` | `async_grpo_trainer.py` | `input_ids`, `completion_mask`, `old_log_probs`, `sampling_mask`, `sampling_mask_counts`, `sampler_ids`, `sampler_log_probs`, `advantage`, `model_version`, `group_id`, `metrics` |
| `RolloutGroup` | `async_grpo_trainer.py` | `prompts`, `completions`, `completions_ids`, `completions_sequences`, `rewards`, `model_version`, `group_id`, tool counts |
| `RolloutQueueDataset` | `async_grpo_trainer.py` | `queue`, `token_allowance`, `max_staleness`, `metrics`, `wait_s`, `consumed_tokens` |
| `TokenBudgetBatcher` | `async_grpo_trainer.py` | `dataset`, `num_processes`, `token_budget`, `metrics` |

## Pseudocode

```python
# rollout worker (child process)
while running:
    prompt = next_prompt()
    env = environment_factory(); env.reset()
    group = generate_group(prompt, tools=env.tools, n=num_generations)
    rewards = score(group)                       # reward funcs + env.get_reward()
    advantages = (rewards - nanmean) / (nanstd + 1e-8)
    if all_equal(rewards): queue.put(group.id); continue
    for rollout, adv in zip(group, advantages):
        queue.put(RolloutSample(..., advantage=adv, model_version=current_version))

# trainer
for batch in TokenBudgetBatcher(RolloutQueueDataset(queue), num_processes, token_budget):
    flat = collate(batch)                          # trie -> flat tensors + tree attention metadata
    out = model(**flat, fused_lm_head=True, **unpad_tree(flat))
    ratio = exp(out.log_probs[token_index] - old_log_probs)
    loss = per_token_objective(ratio, advantages).sum() / (global_tokens / world_size)
    loss.backward(); optimizer.step()
    if step % weight_sync_steps == 0:
        sync_weights(); model_version += 1
```

## Knobs

| Knob | Meaning |
| - | - |
| `token_budget` | Unique tokens per rank forward; defaults to the server's `max_model_len`. |
| `max_staleness` | How old a sample may be before it is dropped. |
| `max_concurrent_rollouts` | Rollouts in flight. |
| `weight_sync_steps` | Training steps between weight pushes. |
| `score_centering` | Use the score-centered objective instead of the clipped one. |
| `vllm_importance_sampling_clip_min/max` | IS band; tokens outside are dropped. |
| `num_sampler_logprobs` | Top-k of the sampler distribution used by score centering. |
| `epsilon`, `epsilon_high` | Clip range (clipped mode). |
| `rollout_worker_timeout` | Heartbeat timeout before the worker is declared hung. |
| `max_tool_calling_iterations` | Tool loop cap. |

## How it connects

- **From §01:** the async GRPO script and `vllm-serve`.
- **From §02:** `_BaseTrainer`, callbacks, distributed helpers.
- **From §07:** the same GRPO idea; this is its asynchronous reimplementation with packed tree attention.
- **From §09:** reward functions, run in the rollout child.
- **From §10:** the vLLM server, `AsyncVLLMClient`, `WeightTransferClient`.
- **From §15:** tree attention kernels and the memory tricks that make packing fit.

## Not confirmed

- (not confirmed) The precise tree-attention kernel used per backend (flex attention, flash attention with block masks, sparse attention). `unpad_tree` and `trl/kernels` decide it; this guide read the data layout, not every kernel path.
- (not confirmed) How the score-centering correction behaves when the sampler's top-k covers very little probability mass. The code guards the tail ratio, but no empirical number was checked.
- (not confirmed) The exact policy for which groups are dropped: the default `compute_advantages` returns all-zero advantages for a constant group, and `_score_group` drops it; a subclass that overrides `compute_advantages` could keep it, which the docstring suggests is not desired.
- The default `max_staleness=4` and `token_budget=None` are the config defaults; (not confirmed) what values TRL's own recipes use.
