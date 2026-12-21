# 10. Finetuning and reinforcement learning: BootstrapFinetune and GRPO

> Scope: `dspy/teleprompt/bootstrap_finetune.py`, `dspy/teleprompt/grpo.py`, `dspy/clients/provider.py`, `dspy/clients/utils_finetune.py`, `dspy/clients/openai.py`, `dspy/clients/lm_local.py`. Source: DSPy commit 7137cc4.

## In one picture

```mermaid
flowchart TD
    P["student program + trainset"] --> BT["bootstrap_trace_data (section 07)"]
    BT --> TR["traces with scores"]
    TR --> AD["adapter.format_finetune_data"]
    AD --> DS["training rows (chat or completion)"]
    DS --> GRP["group by LM (and predictor if not multitask)"]
    GRP --> JOB["lm.finetune(...) -> TrainingJob"]
    JOB --> NEW["new fine-tuned LM"]
    NEW --> STU["student predictors updated"]
    STU --> C["student._compiled = True"]

    P --> RL["GRPO: rollout loop"]
    RL --> RJ["lm.reinforce(...) -> ReinforceJob"]
    RJ --> STEP["job.step(groups of rollout, completion, reward)"]
    STEP --> UPD["model updates in place"]
    UPD --> RL
```

DSPy has two ways to change model weights: supervised finetuning (`BootstrapFinetune`) and reinforcement learning (`GRPO`). Both sit on a provider interface, so the same optimizer code works with hosted APIs (OpenAI, Databricks) or local SGLang servers.

## What this part does

- **`BootstrapFinetune`** turns successful program runs into a supervised training file, starts one finetuning job per LM, and swaps the new model into the student.
- **`GRPO`** (Group Relative Policy Optimization) runs the student many times per input, scores each rollout, groups rollouts per input, and sends `(prompt, completion, reward)` groups to a reinforcement backend that updates the weights step by step.
- **Providers** hide where the job runs: `Provider`, `TrainingJob`, `ReinforceJob`, and the concrete `OpenAIProvider` / `LocalProvider`.

Input: a student with LMs set on every predictor, a trainset, a metric. Output: a student with finetuned LMs, marked compiled.

## File map

| Path | What it holds |
| - | - |
| `teleprompt/bootstrap_finetune.py` | `BootstrapFinetune`, `FinetuneTeleprompter`, `build_call_data_from_trace`, `prepare_student`, `prepare_teacher`, structural checks. |
| `teleprompt/grpo.py` | `GRPO`: rollouts, grouping, reward, training steps, validation. |
| `clients/provider.py` | `Provider`, `TrainingJob`, `ReinforceJob` base classes. |
| `clients/utils_finetune.py` | `TrainDataFormat`, `Message`, `GRPOChatData`, `GRPOGroup`, `GRPOStatus`, `infer_data_format`, `save_data`, `validate_data_format`. |
| `clients/openai.py` | `OpenAIProvider`: hosted finetuning jobs. |
| `clients/lm_local.py` | `LocalProvider`: launch and finetune local SGLang models. |

## How it works, step by step

### 1. Collecting supervised data

`BootstrapFinetune.compile(student, trainset, teacher=None)`:

1. Checks that every predictor has an LM (`all_predictors_have_lms`).
2. Prepares teachers: `prepare_teacher` checks structural equivalence (same predictor count, same names) and that student and teacher share no predictor object.
3. Runs `bootstrap_trace_data` for each teacher. Each result is one dict with `example`, `prediction`, `trace` and `score`.
4. If a metric was given, keeps only entries whose score is truthy.
5. For each predictor trace, calls `adapter.format_finetune_data(signature, demos, inputs, outputs)` to produce one training row. `exclude_demos=True` drops the demos from the prompt. The rows are shuffled with seed 0.

`infer_data_format(adapter)` maps the adapter to a `TrainDataFormat`: `ChatAdapter` (and subclasses such as `JSONAdapter` and `XMLAdapter`) gives `CHAT`. Anything else raises.

### 2. Grouping and launching jobs

Training data is grouped by `(pred.lm, pred_index_or_None)`:

- `multitask=True` (default): `pred_index` is `None`, so one job per unique LM, trained on all predictors' data.
- `multitask=False`: one job per predictor.

`finetune_lms` calls `lm.kill()` on each LM first (to free GPU memory if it is local), then `lm.finetune(**finetune_kwargs)`, which returns a `TrainingJob` (a `Future` subclass with a `status()` method). It waits on `job.result()`, raises if the result is an exception, and joins the job thread.

Finally the student's predictors get the new LMs and, with `exclude_demos`, their demos are cleared. `student._compiled = True`.

### 3. The provider interface

`Provider` hides the backend:

- `TrainingJob(Future)`: `model`, `train_data`, `train_data_format`, `train_kwargs`, `thread`, `status()`.
- `ReinforceJob`: `initialize()`, `step(train_data, train_data_format)`, `save_checkpoint()`, `terminate()`.
- `LM.finetune(train_data, train_data_format, train_kwargs)` and `LM.reinforce(train_kwargs)` delegate to the provider.

`OpenAIProvider` uploads a JSONL file and starts a hosted finetune. `LocalProvider` launches an SGLang server and trains there. `save_data(data)` writes JSONL into `DSPY_FINETUNEDIR` (default `~/.cache/dspy/finetune`) and names the file by a hash of the content, so identical data is reused.

### 4. GRPO: rollouts, groups, rewards

`GRPO(metric, num_train_steps=100, num_dspy_examples_per_grpo_step=1, num_rollouts_per_grpo_step=1, ...)` requires `multitask=True` and `exclude_demos=True`.

`compile`:

1. Validates the student and teachers, and disables the LM cache for the whole run (then restores it).
2. Creates one `ReinforceJob` per unique LM: `lm.reinforce(train_kwargs=...)`.
3. For each of `num_train_steps`:
   - Sample examples from a shuffled trainset.
   - For each example and teacher, run the program `num_rollouts_per_grpo_step` times with cache disabled, using `bootstrap_trace_data` to capture traces and scores.
   - Convert each sample into a `GRPOChatData(messages, completion, reward)` row per predictor invocation.
   - Group the rows per input: a `GRPOGroup` is the list of rollouts for one prompt. Warn if all rollouts are identical (no learning signal).
   - Pad a group that lost rollouts to a format failure by repeating entries until it has exactly `num_rollouts_per_grpo_step`.
   - Ask the job for `pending_batch_ids`, pick a group for each free id, and call `job.step(train_data=[{batch_id, group}, ...], train_data_format=GRPO_CHAT)`.
   - Periodically evaluate the student on a validation set.
4. `job.terminate()` for every job, restore caches, mark the student compiled.

Because the job holds the same LM object that the student uses, `step` updates the student's model in place.

### 5. Variably invoked predictors

A program may call the same predictor a different number of times per example. GRPO handles that with `variably_invoked_predictor_grouping_mode`:

- `truncate` (default): use only up to the shortest count.
- `fill`: pad with a strategy (`randint` or `max`).
- `ragged`: keep variable-length groups.

```mermaid
sequenceDiagram
    participant G as GRPO
    participant S as student
    participant T as teacher
    participant E as bootstrap_trace_data
    participant J as ReinforceJob
    G->>J: lm.reinforce(train_kwargs)
    loop num_train_steps
        G->>G: sample examples
        loop each example, each rollout
            G->>E: run with cache off
            E->>T: teacher(**inputs)
            T-->>E: prediction + trace
            E-->>G: trace with score
        end
        G->>G: build GRPOGroup per prompt
        G->>J: step(groups with batch ids)
        J->>S: model weights updated in place
        G->>G: periodic validation
    end
    G->>J: terminate()
    G-->>S: _compiled = True
```

## Key data structures

| Name | File | Main fields / meaning |
| - | - | - |
| `BootstrapFinetune` | `bootstrap_finetune.py` | `metric`, `multitask`, `train_kwargs` (per LM), `adapter` (per LM), `exclude_demos`, `num_threads`. |
| `GRPO` | `grpo.py` | `metric`, `multitask`, `train_kwargs`, `adapter`, `exclude_demos`, `num_threads`, `num_train_steps`, `rng`, `num_dspy_examples_per_grpo_step`, `num_rollouts_per_grpo_step`, `use_train_as_val`, `num_steps_for_val`, `failure_score`, `format_failure_score`, grouping modes. |
| `TrainDataFormat` | `utils_finetune.py` | Enum: `CHAT`, `COMPLETION`, `GRPO_CHAT`. |
| `GRPOChatData` | `utils_finetune.py` | `messages`, `completion`, `reward`. |
| `GRPOGroup` | `utils_finetune.py` | `batch_id`, `group` (list of `GRPOChatData`). |
| `GRPOStatus` | `utils_finetune.py` | `job_id`, `status`, `current_model`, `checkpoints`, `last_checkpoint`, `pending_batch_ids`. |
| `TrainingJob` | `provider.py` | Future plus `model`, `train_data`, `train_data_format`, `train_kwargs`, `status()`. |

## Pseudocode

```python
# simplified from BootstrapFinetune.compile
def compile(self, student, trainset, teacher=None):
    traces = []
    for t in teachers:
        traces += bootstrap_trace_data(t, trainset, metric=self.metric)
    if self.metric:
        traces = [t for t in traces if t["score"]]

    jobs = {}
    for predictor in student.predictors():
        key = (predictor.lm, None if self.multitask else index_of(predictor))
        if key not in jobs:
            rows = [adapter.format_finetune_data(sig, demos, inputs, outputs)
                    for item in traces for sig, inputs, outputs in item["trace"]]
            predictor.lm.kill()
            jobs[key] = predictor.lm.finetune(train_data=rows, train_data_format=CHAT,
                                             train_kwargs=self.train_kwargs[predictor.lm])

    for key, job in jobs.items():
        new_lm = job.result()
        assign_lm_for_key(student, key, new_lm)
    student._compiled = True
    return student

# simplified from GRPO one step
def grpo_step(jobs, examples):
    for example in examples:
        for teacher in teachers:
            samples = [run_and_trace(teacher, example, cache=False) for _ in range(num_rollouts)]
        for predictor in student.predictors():
            group = [GRPOChatData(messages=..., completion=..., reward=sample_score)
                     for sample in samples]
            batch_id = next_pending_id()
            jobs[predictor.lm].step([{"batch_id": batch_id, "group": group}], GRPO_CHAT)
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `metric` | both | Filter for finetune data, reward source for GRPO. |
| `multitask` | both | One job per LM or one per predictor. |
| `train_kwargs` | both | Provider-specific training settings (epochs, learning rate, ...), per LM or shared. |
| `adapter` | both | Adapter used to render the training rows. |
| `exclude_demos` | both | Drop demos from training prompts. GRPO requires True. |
| `num_threads` | both | Must be at least the number of jobs for finetuning; evaluation concurrency for GRPO. |
| `num_train_steps` | `GRPO` | Number of reinforcement steps. |
| `num_dspy_examples_per_grpo_step` | `GRPO` | Examples per step. |
| `num_rollouts_per_grpo_step` | `GRPO` | Rollouts per example, the group size. |
| `use_train_as_val`, `num_steps_for_val` | `GRPO` | Validation behavior. |
| `failure_score`, `format_failure_score` | `GRPO` | Reward for runtime failure and format failure; the gap between them gives format rewards. |
| `variably_invoked_predictor_grouping_mode` | `GRPO` | `truncate`, `fill`, `ragged`. |
| `DSPY_FINETUNEDIR` | environment | Where JSONL training data is written. |

## How it connects

- **From section 07**: `bootstrap_trace_data` is the data collector for both optimizers.
- **From section 02**: uses `named_predictors`, `_compiled`, `set_lm`.
- **From section 05**: `LM.finetune` / `LM.reinforce` go through the provider attached to the LM; `TrainDataFormat` and JSONL helpers live next to the client code.
- **From section 08**: `BetterTogether` can sequence a prompt optimizer with `BootstrapFinetune`.
- **To section 11**: GRPO uses `Evaluate` for periodic validation.

## Not confirmed

- None.
