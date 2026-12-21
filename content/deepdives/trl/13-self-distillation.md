# 13. Self-distillation: SDPO, SDFT and IW-OPD

> Scope: `trl/experimental/sdpo/`, `trl/experimental/sdft/`, `trl/experimental/iw_opd/`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    subgraph SDPO["SDPO: self-distillation from successful rollouts"]
        P1["prompt"] --> G1["student samples num_generations completions"]
        G1 --> R1["score with reward funcs"]
        R1 --> M1["mine the group: successful rollouts (reward >= threshold) and environment feedback"]
        M1 --> TP1["teacher prompt = original prompt + solution + feedback, re-rendered"]
        TP1 --> T1["teacher forward: student weights conditioned on the better context"]
        G1 --> S1["student forward on the same completion tokens"]
        T1 --> L1["dense per-token divergence on the completion"]
        S1 --> L1
    end
    subgraph SDFT["SDFT: demonstration context"]
        P2["prompt + privileged_context column"] --> TP2["teacher prompt = template(prompt, privileged_context)"]
        TP2 --> T2["teacher forward"]
        P2 --> G2["student generates"]
        G2 --> S2["student forward"]
        T2 --> L2["top-k logit distillation"]
        S2 --> L2
    end
    subgraph IW["IW-OPD: position-weighted on-policy distillation"]
        P3["prompt"] --> G3["student generates"]
        G3 --> T3["teacher scores the same tokens"]
        T3 --> W3["reweight by accumulated teacher-student prefix discrepancy"]
        G3 --> W3
    end
```

Self-distillation removes the external teacher: the model's own weights, conditioned on a better context (a successful solution, feedback, a demonstration), become the teacher. The student is the same model on the plain prompt. The gap between the two distributions is a dense, per-token learning signal, and no separate reward model is needed.

## What this part does

- **SDPO** (`SDPOTrainer`): samples completions, scores them, mines successful ones (and environment feedback) from the group, re-prompts the teacher with that evidence, and distills the teacher's next-token distribution into the policy on the sampled completion tokens.
- **SDFT** (`SDFTTrainer`): the teacher prompt is `template(prompt, privileged_context)`, where `privileged_context` is a dataset column (a demonstration of the correct answer). Defaults to top-k logit distillation.
- **IW-OPD** (`IWOPDTrainer`): on-policy distillation reweighted by the accumulated teacher-student prefix discrepancy, to correct the position bias of on-policy distillation (later tokens are supervised out of distribution).

Input: model, prompts (plus optional feedback / privileged context), and for SDPO a reward function. Output: a trained policy.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/experimental/sdpo/sdpo_trainer.py` | 1,673 | `DistillationLogits`, `SuccessfulRolloutTeacherContextBuilder`, `SDPOTrainer`. |
| `trl/experimental/sdpo/sdpo_config.py` | 646 | `SDPOConfig`: generation, `distillation_*`, teacher kind/rate, reprompt templates. |
| `trl/experimental/sdpo/loss_utils.py` | 135 | `compute_divergence`, top-k / full / sampled-token loss helpers, tail bucket, IS clipping. |
| `trl/experimental/sdpo/teacher_sync.py` | 175 | `is_pure_lora_training`, `SyncTeacherModelCallback`, `PEFTAdapterEMACallback`. |
| `trl/experimental/sdft/sdft_trainer.py` | 1,193 | `DemonstrationTeacherContextBuilder`, `SDFTTrainer`. |
| `trl/experimental/sdft/sdft_config.py` | 474 | `SDFTConfig`: `privileged_context`, teacher template, top-k defaults. |
| `trl/experimental/iw_opd/iw_opd_trainer.py` | 1,804 | `_DistillationCollator`, `_RepeatBatchDataLoader`, `IWOPDTrainer`. |
| `trl/experimental/iw_opd/iw_opd_config.py` | 492 | `IWOPDConfig`: `lmbda`, `beta`, `distillation_objective`, `iw_opd_gamma`, `iw_opd_epsilon`, teacher server. |

## How it works, step by step

### 1. The shared loss helpers

`loss_utils.py` (duplicated in sdpo and sdft) contains:

- `compute_divergence(student_log_probs, teacher_log_probs, alpha)`: `alpha=0` forward KL, `alpha=1` reverse KL, else the generalized JSD with a mixture (the same family as §12).
- `compute_topk_self_distillation_loss`: the student's top-k logits define the support, the teacher is projected onto the same indices, then either the top-k is renormalized or a tail bucket (`add_tail_bucket`) is appended, then the divergence.
- `compute_full_logit_self_distillation_loss`: the same over the whole vocabulary.
- `compute_sampled_token_self_distillation_loss`: only the realized tokens, `log_ratio.detach() * student_logp` (reverse KL only). This is the policy-gradient form: the teacher log-prob is a constant weight on the student's log-prob.
- `apply_importance_sampling_clipping`: multiply the loss by `exp(student - old).clamp(max=clip_coeff)`.

### 2. SDPO: mining the teacher context

`SuccessfulRolloutTeacherContextBuilder.build` runs after generation and scoring:

1. Gather rewards, completions, prompts and feedbacks across ranks.
2. For each sample, look at its generation group:
   - if `use_successful_as_teacher`, every other rollout with `reward >= success_reward_threshold` is a candidate demonstration (`dont_reprompt_on_self_success` excludes the sample itself);
   - environment feedback may also be attached (`include_environment_feedback`, optionally only when no solution exists).
3. Build the teacher prompt with `reprompt_template` (`{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n`), where the solution is wrapped by `solution_template` and the feedback by `feedback_template`.
4. Tokenize the teacher prompt (capped at `max_reprompt_len`) and concatenate the student's completion ids.

So the teacher sees "the same question, plus an example of a successful answer and/or what went wrong", while the student sees only the question. Distilling the teacher into the student moves the student toward the policy that would have produced the good answer.

### 3. SDPO: the teacher model

`teacher_model_kind`:

| Value | Teacher |
| - | - |
| `ema` (default) | An exponential moving average of the student, updated every `teacher_sync_steps` with rate `teacher_update_rate=0.05`. For pure LoRA training, `PEFTAdapterEMACallback` averages the adapter; otherwise `SyncTeacherModelCallback` copies/mixes weights. |
| `live` | The current student. |
| `base` | The initial student, frozen. |

The teacher can also be a separate model or a vLLM server (`use_teacher_server`).

### 4. SDPO: the loss

For each completion token:

- the student's logits and the teacher's logits on the same positions (the teacher prompt is longer, but the loss is aligned on the completion);
- `distillation_mode`: `sampled_token` (default, reverse KL on realized tokens), `topk_logits` (`distillation_topk`), `full_logits`;
- `distillation_alpha`: divergence selector;
- `distillation_is_clip` (default 2.0): IS clipping against the old policy;
- `distillation_weight`: the loss blends the GRPO-style policy loss and the distillation loss: `(1 - w) * policy_loss + w * distillation_loss`. `w=1` is pure self-distillation, `w=0` is plain GRPO.

### 5. SDFT: privileged context

`DemonstrationTeacherContextBuilder`:

- `_compose_teacher_prompt(prompt, privileged_context)` formats `teacher_prompt_template` (`{prompt}\n\n{privileged_context}` by default), keeping any system messages;
- the teacher gets `teacher_prompt_ids + completion_ids`, the student gets `prompt_ids + completion_ids`;
- `generate_from_teacher` optionally generates the completion from the teacher-conditioned prompt instead of the student prompt;
- `num_loss_tokens_to_skip` drops the first completion tokens from the loss.

Defaults: `distillation_mode="topk_logits"`, `distillation_topk=100`, `distillation_alpha=0.5`, `distillation_is_clip=2.0`.

### 6. IW-OPD: importance weighting over the prefix

`IWOPDTrainer` is a frozen snapshot of the pre-refactor `DistillationTrainer` (its own note says it is not maintained). Its `distillation_objective="iw_opd"` reweights the sampled-token distillation signal by the accumulated teacher-student discrepancy over the prefix:

- `iw_opd_gamma` controls the strength of the weighting;
- `iw_opd_epsilon` bounds it.

Intuition: the teacher's distribution on token `t` was computed after a prefix the student may not have produced, so it can be badly off-distribution. The weight shrinks the loss for tokens whose prefix has drifted. It also keeps the older trainer's features: `lmbda` on-policy mixing, `beta` JSD interpolation, local or server teacher, vLLM generation.

```mermaid
flowchart TD
    P["prompt + student completion"] --> Q{"which method?"}
    Q -->|"SDPO"| S1["teacher prompt = prompt + a successful sibling answer and/or feedback"]
    Q -->|"SDFT"| S2["teacher prompt = prompt + privileged context"]
    Q -->|"IW-OPD"| S3["same prompt, weight the token by prefix discrepancy"]
    S1 --> T1["teacher forward on teacher prompt + completion"]
    S2 --> T2["teacher forward on teacher prompt + completion"]
    S3 --> T3["teacher forward, weight bounded by gamma and epsilon"]
    T1 --> L["distill into the student completion tokens"]
    T2 --> L
    T3 --> L
```

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `SDPOConfig` | `sdpo_config.py` | `num_generations`, `max_completion_length`, `loss_type`, `beta`, `epsilon`, `epsilon_high`, `distillation_alpha=1.0`, `distillation_mode="sampled_token"`, `distillation_topk`, `distillation_is_clip=2.0`, `distillation_add_tail`, `distillation_weight=1.0`, `teacher_model_kind="ema"`, `teacher_update_rate=0.05`, `teacher_sync_steps=1`, `max_reprompt_len=10240`, `use_successful_as_teacher=True`, `success_reward_threshold=1.0`, the reprompt/solution/feedback templates |
| `SDFTConfig` | `sdft_config.py` | `distillation_mode="topk_logits"`, `distillation_topk=100`, `distillation_alpha=0.5`, `distillation_is_clip=2.0`, `generate_from_teacher`, `teacher_prompt_template`, `num_loss_tokens_to_skip`, `teacher_model_kind`, `teacher_update_rate`, `teacher_sync_steps` |
| `IWOPDConfig` | `iw_opd_config.py` | `lmbda`, `beta`, `distillation_objective`, `iw_opd_gamma`, `iw_opd_epsilon`, `loss_top_k`, `loss_add_tail`, `num_generations`, teacher server fields |
| `DistillationLogits` | `sdpo_trainer.py`, `sdft_trainer.py` | The student/teacher logits pair for the loss. |

## Pseudocode

```python
# SDPO step
completions = student.generate(prompts, n=num_generations)
rewards = reward_funcs(prompts, completions)
teacher_prompts = reprompt(prompt, solution=best_in_group(rewards), feedback=env_feedback)
s_logits = student(prompt + completion).logits
t_logits = teacher(teacher_prompt + completion).logits
distill = divergence(s_logits, t_logits, alpha, mode, topk) * is_clip(ratio)
policy = grpo_clipped_loss(ratio, advantages)
loss = (1 - distillation_weight) * policy + distillation_weight * distill

# IW-OPD weight, simplified
w_t = exp(-gamma * accumulated_abs_logratio_before_t).clamp(epsilon, 1)
loss_t = w_t * log_ratio_t.detach() * student_logp_t
```

## Knobs

| Knob | Meaning |
| - | - |
| `distillation_mode` | `sampled_token`, `topk_logits`, `full_logits`. |
| `distillation_alpha` | Forward KL (0), reverse KL (1) or JSD in between. |
| `distillation_topk`, `distillation_add_tail` | Top-k support and tail handling. |
| `distillation_is_clip` | IS clipping of the loss (`None` disables). |
| `distillation_weight` | Blend of policy loss and distillation loss (SDPO). |
| `teacher_model_kind`, `teacher_update_rate`, `teacher_sync_steps` | Which teacher and how it moves. |
| `use_successful_as_teacher`, `success_reward_threshold`, `dont_reprompt_on_self_success` | Which rollouts become demonstrations. |
| `reprompt_template`, `solution_template`, `feedback_template`, `include_environment_feedback`, `environment_feedback_only_without_solution`, `remove_thinking_from_demonstration` | What the teacher prompt looks like. |
| `max_reprompt_len` | Cap of the teacher prompt. |
| `privileged_context`, `teacher_prompt_template`, `generate_from_teacher`, `num_loss_tokens_to_skip` | SDFT-only. |
| `iw_opd_gamma`, `iw_opd_epsilon`, `distillation_objective` | IW-OPD weighting. |

## How it connects

- **From §07:** the generation/scoring loop (group sampling, reward functions, advantages) is the GRPO machinery, reused by SDPO.
- **From §12:** the divergence family is the same generalized JSD; this guide's §12 covers the chunked implementation, these trainers the top-k / sampled variants.
- **From §02:** `_BaseTrainer`, `SyncRefModelCallback` (the teacher sync callbacks extend it), `prepare_peft_model`.
- **From §09:** reward functions score the rollouts that SDPO mines.
- **From §10:** vLLM generation, optionally a separate teacher server.

## Not confirmed

- (not confirmed) How much of the total SDPO gain comes from the self-distillation term versus the successful-rollout mining. The paper and the docstrings describe the design; this guide read no ablations.
- (not confirmed) The exact EMA behavior under FSDP with a sharded adapter. `PEFTAdapterEMACallback` is only used for pure LoRA training; other setups fall back to `SyncTeacherModelCallback`.
- IW-OPD is explicitly a frozen snapshot: (not confirmed) whether bug fixes made to `DistillationTrainer` after the refactor are manually backported.
- The default `success_reward_threshold=1.0` assumes binary rewards. (not confirmed) How it behaves with continuous reward scales is not documented.
