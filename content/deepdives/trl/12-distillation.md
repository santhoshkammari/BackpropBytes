# 12. Distillation: on-policy JSD, GKD and the async variants

> Scope: `trl/trainer/distillation_trainer.py`, `trl/trainer/distillation_config.py`, `trl/experimental/gkd/`, `trl/experimental/server_distillation/`, `trl/experimental/async_distillation/`. Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    D["prompt dataset"] --> S["student generates its own completion (on-policy)"]
    S --> SH["student hidden states on the completion tokens"]
    S --> TH["teacher forward on the same tokens (no grad)"]
    SH --> P1["student lm_head, chunked"]
    TH --> P2["teacher lm_head, chunked"]
    P1 --> J["generalized JSD per token: beta=0 forward KL, beta=1 reverse KL, else JSD"]
    P2 --> J
    J --> M["mask prompt, padding, tool tokens"]
    M --> L["sum / num_items_in_batch"]
    L --> OPT["optimizer step"]
```

Knowledge distillation here is not supervised imitation of a fixed dataset: the student generates its own completions, and the teacher scores exactly those tokens. The student therefore learns from its own mistakes (the "on-policy" part of the paper), and the loss is a divergence between the two next-token distributions at every completion position rather than a cross-entropy against hard labels.

## What this part does

- `DistillationTrainer` (stable API): on-policy distillation of one or more teachers into a student, with a generalized Jensen-Shannon divergence controlled by `beta`, chunked over the vocabulary so the full `(B, C, V)` logits are never materialized.
- `GKDTrainer` (experimental): the GKD formulation on top of `SFTTrainer`, with the on-policy ratio `lmbda`, optional teacher-generated data (`seq_kd`), and a fixed set of teacher logits.
- `ServerDistillationTrainer` (experimental): distillation where the teacher lives behind a server.
- `AsyncDistillationTrainer` (experimental): the async, rollout-worker version for a vLLM server.

Input: student model, teacher model(s), prompts, `DistillationConfig`.
Output: a student trained to match the teachers.

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/trainer/distillation_config.py` | 463 | `DistillationConfig`: teacher model options, `beta`, `temperature`, generation, vLLM. |
| `trl/trainer/distillation_trainer.py` | 2,568 | `_chunked_divergence_loss`, `DistillationTrainer`: generation with tools/environments, teacher forwards, chunked JSD loss. |
| `trl/experimental/gkd/gkd_config.py` | 110 | `GKDConfig`: `lmbda`, `seq_kd`, `beta`, `temperature`, `max_new_tokens`, teacher. |
| `trl/experimental/gkd/gkd_trainer.py` | 450 | `GKDTrainer(SFTTrainer)`: on-policy generation mix, `generalized_jsd_loss`, `compute_loss`. |
| `trl/experimental/server_distillation/` | ~650 | Server-backed distillation: its own copy of the JSD function and prompt-length reduction. |
| `trl/experimental/async_distillation/` | ~3,900 | Async distillation: rollout worker, vLLM client, weight transfer, trainer. |
| `trl/experimental/distillation/__init__.py` | 48 | Deprecated re-export of the now-stable `DistillationConfig` / `DistillationTrainer`. |

## How it works, step by step

### 1. The config

`DistillationConfig` extends `_BaseConfig` with:

| Group | Fields (defaults) |
| - | - |
| Teacher | `teacher_model_name_or_path`, `teacher_model_revision`, `teacher_model_init_kwargs`, `disable_dropout` |
| Divergence | `beta=1.0`, `temperature=1.0` |
| Generation | `max_completion_length`, `temperature`, `top_p`, `top_k`, `min_p`, `generation_kwargs`, `chat_template_kwargs`, `repetition_penalty`, `cache_implementation`, `shuffle_dataset`, `pad_to_multiple_of` |
| vLLM | `use_vllm`, `vllm_mode`, `vllm_model_impl`, `vllm_enable_sleep_mode`, `vllm_structured_outputs_regex`, server host/port/timeout, `vllm_gpu_memory_utilization`, `vllm_max_model_length`, `vllm_tensor_parallel_size` |

`beta` is the divergence selector, not a KL-penalty coefficient: 0.0 is forward KL (`KL(teacher || student)`), 1.0 is reverse KL, in between is the generalized JSD. `temperature` softens both distributions before the divergence.

### 2. On-policy generation

Like GRPO, the trainer serves a generation batch and buffers it over `steps_per_generation` (`_prepare_inputs`). `_generate` reuses the same machinery as §07: chat template, vLLM or transformers generation, a tool loop (`_tool_call_loop`) with environments, and a `tool_mask`.

The difference from GRPO: no rewards and no advantages. The generated completion is only the input of the divergence.

### 3. The teacher forward

For each teacher (a dict of teachers is allowed, selected per row by a `teacher_id` column):

- the teacher backbone runs on the same `input_ids` / `attention_mask` under `no_grad`;
- only the last hidden state on the completion positions is kept (`_get_last_hidden_state`);
- the teacher's `lm_head` is applied chunk by chunk, never the full vocabulary at once.

Every teacher must share the student's vocabulary; hidden widths may differ, since each model projects through its own head.

### 4. The chunked divergence

`_chunked_divergence_loss`:

1. Flattens the hidden states, keeps only valid completion positions (on Triton devices; elsewhere it projects all positions and masks afterwards, to avoid recompiling on every batch shape).
2. Calls `ChunkedDivergenceFunction.apply(h_s, W_s, b_s, h_t, W_t, b_t, beta, temperature, student_logit_scale, student_softcap, teacher_logit_scale, teacher_softcap, vocab_size)`, which computes the per-token generalized JSD tile by tile.
3. Sums the per-token divergence and the student entropy, and normalizes by `num_items_in_batch` (gradient-accumulation correct) or by the local valid-token count.

```mermaid
flowchart TD
    B["batch: prompt + completion"] --> S["student forward on the completion"]
    B --> T["teacher forward under no_grad, completion hidden states"]
    T --> TH["teacher lm_head, chunk by chunk"]
    S --> SH["student lm_head, chunk by chunk"]
    SH --> DIV["ChunkedDivergenceFunction"]
    TH --> DIV
    BETA["beta: 0 = forward KL, 1 = reverse KL, between = JSD"] --> DIV
    DIV --> L["sum the per-token divergence / num_items_in_batch"]
    L --> M["student entropy, logged"]
```

The per-token divergence, for student `p`, teacher `q` and mixture `m = (1-beta) p + beta q`:

```text
beta == 0:  KL(q || p)  = sum q (log q - log p)
beta == 1:  KL(p || q)  = sum p (log p - log q)
otherwise:  beta * KL(q || m) + (1 - beta) * KL(p || m)
```

The logit post-processing is applied before the divergence: `logit_scale`, `lm_head_multiplier`, `logits_scaling`, `logits_mup_width_multiplier`, `final_logit_softcapping` (Gemma's `softcap * tanh(logits / softcap)`), then the temperature.

The trainer also handles tied embeddings, DTensor `lm_head` weights under FSDP2 (one `full_tensor()` gather, reused by every chunk), offloaded heads (`align_module_device`), and padded vocabularies (`unpadded_vocab_size`).

### 5. GKD (experimental)

`GKDTrainer` is the older, simpler formulation on top of `SFTTrainer`:

- each batch, with probability `lmbda`, the student generates a new completion (on-policy), replacing the dataset labels;
- otherwise, with `seq_kd=True`, the teacher generates the completion (sequence-level KD);
- otherwise, the dataset completion is used (off-policy);
- `compute_loss` runs both models on the full sequence and computes `generalized_jsd_loss(student_logits[:, :-1], teacher_logits[:, :-1], beta, labels[:, 1:])`.

It materializes the full logits of both models (no chunking), and `max_new_tokens` bounds the generated part. It is the reference implementation; `DistillationTrainer` is its production-grade rewrite.

### 6. Server and async variants

- `ServerDistillationTrainer` keeps the teacher behind a server. It carries its own copy of `_jsd_divergence` (the base trainer moved to the chunked loss; the server path is quarantined until it is re-pointed at the stable base, issue #6449).
- `AsyncDistillationTrainer` mirrors `AsyncGRPOTrainer` (§11): rollout worker, vLLM server, weight transfer, tree packing, and a student-only chunked loss adapted to that layout.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `DistillationConfig` | `distillation_config.py` | `teacher_model_name_or_path`, `teacher_model_init_kwargs`, `beta=1.0`, `temperature=1.0`, `max_completion_length`, generation and vLLM fields |
| `DistillationTrainer` | `distillation_trainer.py` | `teacher_models` (dict id -> model), `_multi_teacher`, `beta`, `temperature`, `_metrics` |
| `GKDConfig` | `gkd_config.py` | `teacher_model_name_or_path`, `lmbda=0.5`, `seq_kd=False`, `beta=0.5`, `temperature=0.9`, `max_new_tokens=42` |
| `GKDTrainer` | `gkd_trainer.py` | `teacher_model`, `generation_config`, `lmbda`, `seq_kd`, `beta`, `temperature` |
| `ChunkedDivergenceFunction` | `trl/kernels/chunked_divergence.py` | forward: hidden states + head weights + `beta` + temperature; backward: gradients on the student hidden states and head |

## Pseudocode

```python
def _compute_loss(self, student, inputs, num_items_in_batch):
    p_ids, p_mask, c_ids, c_mask = inputs["prompt_ids"], inputs["prompt_mask"], inputs["completion_ids"], inputs["completion_mask"]
    h_s = student_backbone(prompt + completion, attention_mask)[:, -len(completion):]
    loss = 0
    for teacher in teachers_for_this_batch:
        h_t = teacher_backbone(prompt + completion, no_grad)[:, -len(completion):]
        loss += chunked_jsd(h_s, student.lm_head, h_t, teacher.lm_head,
                            beta=self.beta, temperature=self.temperature, mask=c_mask)
    return loss / num_items_in_batch

# GKD, simpler
def compute_loss(self, model, inputs):
    s = model(**inputs)
    t = teacher(**inputs)          # no_grad, eval
    return generalized_jsd_loss(s.logits[:, :-1], t.logits[:, :-1], labels=inputs["labels"][:, 1:],
                                beta=self.beta)
```

## Knobs

| Knob | Meaning |
| - | - |
| `beta` | Divergence: 0 forward KL, 1 reverse KL, between generalized JSD. |
| `temperature` | Softmax temperature applied to both models. |
| `teacher_model_name_or_path`, `teacher_model_revision`, `teacher_model_init_kwargs` | Which teacher(s) and how to load them. |
| `max_completion_length` | Length of the student's on-policy completions. |
| `lmbda`, `seq_kd`, `max_new_tokens` | GKD only: on-policy probability, teacher-generated data, generation cap. |
| `use_vllm`, vLLM fields | Generate faster. |
| `use_online` / server fields | Server distillation (teacher served remotely). |

## How it connects

- **From §01:** the `distillation` script.
- **From §02:** `_BaseTrainer`, `_BaseConfig`, `_forward_redirection` for DDP/FSDP correctness.
- **From §03:** chat templates and dataset formatting.
- **From §07:** the generation-batch layout, the tool loop and the environment protocol are shared.
- **From §09:** reward functions are only used here when an environment defines `get_reward` (logged, never in the loss).
- **From §11:** the async distillation trainer mirrors the async GRPO design.
- **From §15:** `ChunkedDivergenceFunction` lives in the kernels package.

## Not confirmed

- (not confirmed) The exact tile size and memory profile of `ChunkedDivergenceFunction`. It lives in `trl/kernels`; this guide read its interface, not its Triton implementation.
- (not confirmed) Whether `beta=1.0` (reverse KL, the default) is TRL's recommended value for distillation, or just the config default. The docstring describes the modes, not a recommendation.
- The deprecated `trl.experimental.distillation` path re-exports the stable classes with a `FutureWarning`. (not confirmed) When it will be removed beyond "v2.0.0".
