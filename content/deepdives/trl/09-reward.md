# 09. Rewards: reward functions and the reward model

> Scope: `trl/rewards/`, `trl/trainer/reward_trainer.py`, `trl/trainer/reward_config.py`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    subgraph READY["ready-made reward functions (trl/rewards)"]
        AR["accuracy_reward: math verify the answer"]
        RR["reasoning_accuracy_reward: strip reasoning first"]
        CR["get_cosine_scaled_reward: correctness x length"]
        TF["think_format_reward: think tags well formed"]
        RP["get_repetition_penalty_reward: repeated n-grams"]
        SO["get_soft_overlong_punishment: DAPO length penalty"]
    end
    subgraph CUSTOM["your own reward"]
        CF["python callable(prompts, completions, completion_ids, **columns)"]
        RM["reward model: nn.Module, logits[:, 0]"]
    end
    READY --> GRPO["GRPOTrainer / RLOOTrainer: reward_funcs"]
    CUSTOM --> GRPO
    DATA["preference dataset: prompt, chosen, rejected"] --> RT["RewardTrainer: Bradley-Terry loss"]
    RT --> ORM["trained ORM"]
    ORM -->|"pass the model as a reward function"| GRPO
```

There are two reward stories in TRL: a small library of ready-made reward functions used by the RL trainers, and a trainer that fits a reward model on preference data. The first scores text with rules or math verification; the second learns a scalar score from human comparisons.

## What this part does

- `trl/rewards/` provides reward functions with the signature the RL trainers call: `fn(prompts=..., completions=..., completion_ids=..., **dataset_columns) -> list[float | None]`. Returning `None` marks a row as unscorable for that function.
- `RewardTrainer` trains an outcome reward model (ORM) on `(chosen, rejected)` pairs with the Bradley-Terry loss. Its output is a sequence-classification model that GRPO/RLOO can then use as a reward function (an `nn.Module` reward).

Input: completions plus dataset columns (for the functions), or a preference dataset (for the trainer).
Output: a list of scalar rewards, or a trained reward model.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/rewards/accuracy_rewards.py` | 386 | `accuracy_reward`, `get_cosine_scaled_reward`, `reasoning_accuracy_reward`, the grading worker. |
| `trl/rewards/format_rewards.py` | 50 | `think_format_reward`. |
| `trl/rewards/other_rewards.py` | 138 | `get_repetition_penalty_reward`, `get_soft_overlong_punishment`. |
| `trl/rewards/__init__.py` | 35 | Lazy exports. |
| `trl/trainer/reward_config.py` | 208 | `RewardConfig`. |
| `trl/trainer/reward_trainer.py` | 905 | `DataCollatorForPreference`, `RewardTrainer`. |

## How it works, step by step

### 1. The reward-function contract

The RL trainers call each reward function with keyword arguments:

- `prompts`: the prompt texts or conversations;
- `completions`: the generated texts or messages;
- `completion_ids`: the token ids;
- every other dataset column (e.g. `solution`, `image`, `environment`);
- `trainer_state`: the live `TrainerState`, for curriculum-style shaping;
- `log_extra(column, values)` and `log_metric(name, value)`: hooks that fill the completions table and the metrics;
- `environments`: the per-completion environment instances, when environments are used.

A function must return exactly one value per prompt-completion pair: a float, or `None`.

### 2. The ready-made functions

| Function | What it computes |
| - | - |
| `accuracy_reward(completions, solution, ...)` | Grades the answer against the gold solution with `math-verify` (`_grade`). If both parse, the math comparison gives 1.0 or 0.0; if the gold is not parseable, returns `None`. Requires the `math_verify` extra. |
| `reasoning_accuracy_reward(completions, solution, reasoning_delimiters=["</think>"], ...)` | Drops the reasoning up to the last delimiter, then grades the rest like `accuracy_reward`. |
| `get_cosine_scaled_reward(max_len, min_value_wrong=-1.0, max_value_wrong=-0.5, min_value_correct=0.5, max_value_correct=1.0)` | Correctness from `accuracy_reward`, scaled by a cosine of the completion length. Correct short answers get the highest reward; wrong short answers are penalized most. |
| `think_format_reward(completions)` | 1.0 if the content matches `^<think>(?!.* thinking)(.*?)</think>.*$`, else 0.0. |
| `get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)` | `(1 - unique n-grams / total n-grams) * max_penalty` on token ids. 0 for no repetition, down to `max_penalty`. |
| `get_soft_overlong_punishment(max_completion_len, soft_punish_cache)` | DAPO Eq. 13: 0 below `L_max - L_cache`, a linear ramp down to -1 between, -1 above `L_max`. |

The factory functions return callable objects (`_CosineScaledReward`, `_RepetitionPenalty`, `_SoftOverlongPunishment`) rather than closures, so they stay picklable: the async GRPO rollout worker forwards reward functions to a spawned process.

`accuracy_reward` uses a persistent grading worker (`_grading_loop`): a child process receives (gold, answer) pairs over a pipe and returns the parsed strings and reward, so the main process never blocks on a slow parse and a crash in `math-verify` cannot take down training.

### 3. `RewardTrainer` (the ORM)

`RewardConfig` adds to `_BaseConfig`: `max_length`, `center_rewards_coefficient`, `eos_token`, `chat_template_path`, `pad_to_multiple_of`, `disable_dropout`, `dataset_num_proc`, `activation_offloading`.

- **Model:** `AutoModelForSequenceClassification` with `num_labels=1`, or a given classification model / PEFT model. With PEFT, the docs recommend `modules_to_save=["score"]`.
- **Dataset:** `_prepare_dataset` accepts raw preference data (`prompt` optional, `chosen`, `rejected`) or pre-tokenized data (`chosen_ids`, `rejected_ids`; legacy `chosen_input_ids` is renamed with a `FutureWarning`). It adds EOS to non-conversational text, tokenizes with the chat template (tools and per-example `chat_template_kwargs` supported), and filters sequences longer than `max_length`.
- **Collator:** `DataCollatorForPreference` pads `chosen_ids` and `rejected_ids`, and passes `margin` when present.
- **Loss** (`compute_loss`):

```python
outputs = model(**inputs)
rewards_chosen, rewards_rejected = torch.chunk(outputs.logits.squeeze(-1), chunks=2)
loss = -logsigmoid(rewards_chosen - rewards_rejected - margin).mean()
if center_rewards_coefficient is not None:
    loss += center_rewards_coefficient * mean((rewards_chosen + rewards_rejected) ** 2)
```

The second term pulls both rewards toward zero, which keeps their scale bounded (an ORM is only defined up to a constant offset otherwise).

```mermaid
flowchart LR
    P["preference rows: prompt, chosen, rejected"] --> T["tokenize with the chat template, add EOS, filter by max_length"]
    T --> C["DataCollatorForPreference: pad chosen and rejected"]
    C --> M["AutoModelForSequenceClassification, num_labels=1"]
    M --> S["logits.squeeze(-1), chunk into 2"]
    S --> RC["rewards_chosen"]
    S --> RR["rewards_rejected"]
    RC --> L["-logsigmoid(chosen - rejected - margin).mean()"]
    RR --> L
    L --> CEN["optional: center_rewards_coefficient * mean((chosen + rejected)^2)"]
```

- **Metrics:** `min_reward`, `mean_reward`, `max_reward`, `accuracy` (chosen > rejected), `margin`, `num_tokens`.

### 4. How the two halves meet

A trained reward model is used by GRPO in one of two ways:

- as an `nn.Module` in `reward_funcs`: the trainer tokenizes prompt+completion, runs it under `inference_mode`, and takes `logits[:, 0]`;
- as a string or path: the trainer loads it with `AutoModelForSequenceClassification.from_pretrained(..., num_labels=1)`.

The rule-based functions are simply Python callables in the same list. Reward weights then mix all of them into one scalar per completion (§07).

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| reward function | `trl/rewards/*.py` | `__name__`, `__call__(completions, **kwargs) -> list[float \| None]` |
| `RewardConfig` | `reward_config.py` | `max_length`, `center_rewards_coefficient`, `eos_token`, `chat_template_path`, `pad_to_multiple_of`, `disable_dropout`, `dataset_num_proc`, `activation_offloading` |
| `DataCollatorForPreference` | `reward_trainer.py` | `pad_token_id`, `max_length`, `pad_to_multiple_of`; returns `input_ids`, `attention_mask`, optional `margin` |
| `RewardTrainer` | `reward_trainer.py` | `_metrics`, `_total_train_tokens`, `_tp_size`, `maybe_activation_offload_context` |

## Pseudocode

```python
# a reward function
def my_reward(completions, solution, **kwargs):
    return [1.0 if check(c, s) else 0.0 for c, s in zip(completions, solution)]

# the ORM
def compute_loss(self, model, inputs):
    rewards = model(**inputs).logits.squeeze(-1)      # (2B,)
    chosen, rejected = rewards.chunk(2)
    loss = -logsigmoid(chosen - rejected - inputs.get("margin", 0)).mean()
    if center_rewards_coefficient:
        loss += center_rewards_coefficient * ((chosen + rejected) ** 2).mean()
    return loss
```

## Knobs

| Knob | Meaning |
| - | - |
| `math_verify` extra | Needed by `accuracy_reward` and the cosine-scaled reward. |
| `ngram_size`, `max_penalty` | Repetition penalty strength. |
| `max_completion_len`, `soft_punish_cache` | DAPO length penalty shape. |
| `max_len`, `min/max_value_correct/wrong` | Cosine length scaling. |
| `center_rewards_coefficient` | Pull ORM rewards toward zero. |
| `max_length`, `pad_to_multiple_of` | ORM data limits. |
| `margin` column | Minimum desired chosen-rejected gap. |

## How it connects

- **From §01:** the `reward` script trains the ORM; the `grpo` / `rloo` scripts take `reward_funcs`.
- **From §02:** `_BaseTrainer`, `_BaseConfig`, `maybe_activation_offload_context`.
- **From §03:** `_tokenize`, `apply_chat_template`, `is_conversational`.
- **To §07 and §08:** every reward function here is a valid `reward_funcs` entry, and the ORM can be passed as a module reward.

## Not confirmed

- (not confirmed) How the grading worker recovers from a hard crash of the child process. The code starts it once; the restart behavior was not read line by line.
- (not confirmed) Whether `reasoning_accuracy_reward` handles nested or partial ` thinking` blocks the same way as `think_format_reward`'s regex. It only splits on the last delimiter.
- The default `max_penalty=-1.0` and `ngram_size=3` are the function defaults; (not confirmed) whether TRL's own recipes override them.
