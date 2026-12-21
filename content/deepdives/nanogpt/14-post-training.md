# 14. Post-training: SFT, RL and the chat tasks

> Scope: `tasks/*.py`, `scripts/chat_sft.py`, `scripts/chat_rl.py`, `scripts/chat_eval.py`, `scripts/chat_cli.py`, `nanochat/execution.py` (nanochat). Source: nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Pretrained base model"] --> B["SFT: supervised fine-tuning"]
    B --> C["Mixture: SmolTalk, MMLU x3, GSM8K x4"]
    C --> D["Render each conversation with a loss mask"]
    D --> E["Pack rows, mask user and padding to -1"]
    E --> F["Train with MuonAdamW, warm-started optimizer"]
    F --> G["Chat model checkpoint"]
    G --> H["RL on GSM8K with GRPO-like REINFORCE"]
    H --> I["Sample k answers per question with the engine"]
    I --> J["Reward 0 or 1 from the answer check"]
    J --> K["Advantage = reward minus batch mean"]
    K --> L["Loss = - sum logp times advantage over valid tokens"]
    L --> M["RL checkpoint"]
    G --> N["Chat evaluation and CLI"]
    M --> N
```

```mermaid
sequenceDiagram
    participant R as chat_rl rank
    participant T as GSM8K task
    participant E as Engine
    participant M as model
    R->>T: my slice of train examples
    T-->>R: question and reference answer
    R->>R: render_for_completion (drop the answer)
    R->>E: generate_batch(prompt, k samples)
    E-->>R: k completions
    R->>T: reward(conversation, completion)
    T-->>R: 0 or 1
    R->>R: advantage = reward - mean
    R->>M: forward(padded inputs, targets)
    M-->>R: per-token NLL
    R->>R: loss = -(NLL * advantage).sum / valid tokens
    R->>M: backward, optimizer step
```

## What this part does

Pretraining teaches a model to continue text. Post-training teaches it to hold a conversation, follow a format, and solve problems with tools.

- SFT input: `(prompt, answer)` conversations. Output: the same model, biased toward assistant replies.
- RL input: a task with a checkable reward. Output: the model, nudged toward answers that earn reward.

nanoGPT has no post-training at all. Its fine-tuning is just training with `init_from=gpt2*` and a smaller LR (§01). The full chat pipeline lives in nanochat.

## File map

| Path | What it is |
| - | - |
| `tasks/common.py` | `Task` base with slicing, `TaskMixture`, `TaskSequence`, `render_mc`, `load_hub_dataset`. |
| `tasks/mmlu.py` | Multiple-choice, 4 letters, `evaluate` compares the letter. |
| `tasks/arc.py` | ARC-Easy / ARC-Challenge, letters from the dataset. |
| `tasks/gsm8k.py` | Math word problems. Parses `<<expr=result>>` into python tool parts. `reward` reuses `evaluate`. |
| `tasks/humaneval.py` | Code generation, scored by execution. |
| `tasks/smoltalk.py` | General chat conversations. |
| `scripts/chat_sft.py` | The SFT loop and data mixture. |
| `scripts/chat_rl.py` | The RL loop. |
| `scripts/chat_eval.py` | Task scores with the engine. |
| `scripts/chat_cli.py` | Interactive chat. |
| `nanochat/execution.py` | Sandboxed-ish Python execution for HumanEval. |

## How it works, step by step

### 1. The Task abstraction

`Task(start, stop, step)` is a lightweight view over a dataset. `__len__` is `ceil((stop-start)/step)`, and `__getitem__` maps a logical index to a physical one. A task provides:

- `eval_type`: `categorical` or `generative`.
- `num_examples()` and `get_example(i)`, which returns a conversation dict.
- `evaluate(conversation, response)`, which scores a model answer.

`TaskMixture` concatenates tasks and shuffles the index map with `random.Random(42)`, so the mixture is deterministic and tasks are interleaved rather than trained in blocks. Passing the same task twice oversamples it. That is exactly how MMLU x3 and GSM8K x4 are built.

### 2. Prompt formats

`render_mc(question, letters, choices)` writes:

```text
Multiple Choice question: <question>
- <choice>=<letter>
...

Respond only with the letter of the correct answer.
```

Two details are deliberate, and the docstring says why: the letter comes *after* the choice (small models bind it better), and there is no space between `=` and the letter, because the assistant's answer is just `A`, and `" A"` is a different token from `"A"`.

GSM8K is different. Its answers contain calculator spans like `<<12/60=0.2>>`. The task splits on those spans and emits `{"type": "python", "text": "12/60"}` followed by `{"type": "python_output", "text": "0.2"}`. The tokenizer then renders them with the python start/end tokens and the output start/end tokens (§02). This is how the model learns the tool-call format that the engine later executes (§12).

### 3. SFT

`chat_sft.py`:

1. Loads the base checkpoint and inherits `max_seq_len`, batch sizes and LRs from its metadata, unless the CLI overrides them.
2. Builds the optimizer and optionally warm-starts it from the pretrain optimizer shards, then restores the fresh SFT LRs.
3. Multiplies every LR by `--init-lr-frac` (default 0.8).
4. Builds a mixture: SmolTalk train (460K rows), MMLU auxiliary train x3, GSM8K train x4. Validation is the matching test splits.
5. Runs the packed, masked conversation loader (§03) and the usual loop (§08), with `progress` driving a warmup/constant/warmdown schedule.
6. Evaluates bpb and ChatCORE, saves a `chatsft_checkpoints/d<depth>` checkpoint.

The loss mask is the heart of it: the model is trained on assistant tokens only. It learns to produce answers, not to imitate the user.

### 4. RL

`chat_rl.py` implements a simplified GRPO, and the docstring lists exactly how it differs from the paper version:

1. No trust region, so no KL penalty to a reference model.
2. On-policy, so no PPO ratio and no clipping.
3. DAPO-style token-level normalization.
4. Advantage is `reward - mean`, not a z-score.

The rollout generator:

- Each rank takes every `world_size`-th GSM8K train example.
- `render_for_completion` drops the ground-truth answer and primes `<|assistant_start|>`.
- The engine samples `num_samples` completions per question, in chunks of `device_batch_size` to avoid OOM.
- Each completion is decoded and scored by `GSM8K.reward`, which extracts the number after `####` and compares it to the reference.
- Sequences are padded to the longest, padded tokens get mask 0, targets at mask 0 become -1.
- Advantage is computed per batch.

The loss:

```python
logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)   # NLL
pg_obj = (logp * advantages.unsqueeze(-1)).sum()
pg_obj = pg_obj / ((targets >= 0).sum().clamp(min=1) * num_passes * examples_per_rank)
loss = -pg_obj
loss.backward()
```

Maximizing `logp * advantage` means: make good answers more likely, bad answers less likely. The normalization keeps the loss magnitude independent of sequence length and batch composition.

Evaluation is pass@k: sample k answers per question, count a question correct if any of the first k is correct, average. Results are all-reduced across ranks.

### 5. Chat evaluation and CLI

- `chat_eval.py` runs ARC, MMLU, GSM8K and HumanEval through the engine and aggregates ChatCORE.
- `chat_cli.py` is a read-eval-print loop over the engine, so you can talk to the model.
- `execution.py` runs generated code for HumanEval with a timeout and captures its output.

### 6. Task slicing, in one formula

`Task(start, stop, step)` is a view, not a copy:

```python
len(task)  = ceil((stop - start) / step)
task[i]    = get_example(start + i * step)
```

Three asserts guard it: `start >= 0`, `stop >= start` (when given), `step >= 1`. A slice is how a rank takes its share or how a test takes 5 examples without downloading or copying anything.

`TaskMixture` and `TaskSequence` are themselves tasks, so they can be sliced too. That is how `chat_sft.py` builds a mixture and then hands the same object to the loader.

### 7. Why TaskMixture shuffles

If you concatenate tasks, the training sees all of MMLU, then all of GSM8K, and the gradient drifts from one style to the other. `TaskMixture` builds `[(task_idx, local_idx), ...]` for every example, then shuffles that list with `random.Random(42)`.

Two consequences:

- The order is deterministic across runs and ranks, which matters for reproducibility.
- Oversampling is free: pass the same task twice in the list, and its examples appear twice in the index map. That is exactly how MMLU x3 and GSM8K x4 are built, rather than by copying data.

`TaskSequence` is the opposite: it keeps the order, for curricula where task B should follow task A.

### 8. GSM8K: spans, reward, and limits

GSM8K answers contain calculator calls in `<<expr=result>>` markers. `get_example` splits the answer with `re.split(r'(<<[^>]+>>)', answer)`, keeping the delimiters. For each marker it splits on the *last* `=`, emits a `python` part with the expression and a `python_output` part with the result, and emits the surrounding text as `text` parts.

Training on that teaches the model to call the tool and to use its output. At inference the engine executes the python part and forces the output tokens (§12).

The reward is simple:

```python
ref  = extract_answer(last_text_part)   # after "#### "
pred = extract_answer(completion)
return int(pred == ref)
```

`extract_answer` matches `#### (-?[0-9.,]+)`, strips, and removes commas. It compares *strings*, so `10` and `10.0` are different, and a missing `####` is `None`, which is wrong even if the model said the right number. The docstring admits this is the simple version and suggests format matching later.

### 9. The RL loss, line by line

```python
logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)  # NLL per token
pg_obj = (logp * advantages.unsqueeze(-1)).sum()
pg_obj = pg_obj / ((targets >= 0).sum().clamp(min=1) * num_passes * examples_per_rank)
loss = -pg_obj
```

- `logp` is the log-probability the model assigns to the token that was actually generated, because the target is that token. Cross-entropy with `'none'` gives `-log p`, so the negation gives `log p`.
- Multiplying by the advantage and summing gives the policy-gradient objective: increase the log-prob of better-than-average samples, decrease it for worse ones.
- Dividing by the number of valid tokens, the number of passes and the examples per rank makes the loss a per-token mean. Without it, longer completions would dominate the gradient.
- `targets >= 0` excludes padding and user turns, which are set to -1.

The advantage is `reward - mean(rewards)` over the batch, not a z-score and not normalized by a value baseline. That is the "GRPO-like" part: the group mean is the baseline.

### 10. What pass@k measures

For each question the code samples `k` answers and checks each one. A question counts as solved if any of the first `k` is correct, and the score is the fraction of solved questions. This is pass@k in the usual sense: it rewards diversity, because with a single sample the score is plain accuracy, and with more samples the model gets more chances.

Results are all-reduced across ranks, so the printed number covers the whole evaluation set, not one rank's slice.

## Key data structures

| Thing | Fields / meaning |
| - | - |
| Conversation | `{"messages": [{"role": "user" or "assistant", "content": str or list of parts}]}` |
| Message part | `{"type": "text" or "python" or "python_output", "text": str}` |
| Task | `start`, `stop`, `step`, plus the dataset. |
| SFT row | `ids`, `mask` (1 = train on it), packed to `max_seq_len + 1`. |
| RL sample | `sequences`, `inputs`, `targets`, `rewards`, `advantages`. |

## Pseudocode

Simplified SFT example:

```python
ids, mask = tokenizer.render_conversation(conversation)
inputs  = ids[:-1]
targets = [t if m else -1 for t, m in zip(ids[1:], mask[1:])]
loss = model(inputs[None], targets[None])
```

Simplified RL step:

```python
for question in my_questions:
    prompt = render_for_completion(question)
    samples = engine.generate_batch(prompt, num_samples=k, max_tokens=256, temperature=1.0)
    rewards = [task.reward(question, decode(s[len(prompt):])) for s in samples]
    adv = rewards - mean(rewards)
    logp = -model(inputs, targets, loss_reduction="none")
    loss = -(logp * adv[:, None]).sum() / (targets >= 0).sum()
    loss.backward()
optimizer.step()
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `--mmlu-epochs`, `--gsm8k-epochs` | `chat_sft.py` | Over/under-sampling in the SFT mixture. |
| `--init-lr-frac`, `--warmup-ratio`, `--warmdown-ratio`, `--final-lr-frac` | `chat_sft.py` | SFT schedule. |
| `--load-optimizer` | `chat_sft.py` | Warm-start momentum from pretraining. |
| `--num-samples`, `--examples-per-step`, `--max-new-tokens`, `--temperature`, `--top-k` | `chat_rl.py` | Rollouts. |
| `--device-batch-size` | both | Rows per forward, to fit VRAM. |
| `--model-tag`, `--model-step` | all chat scripts | Which checkpoint to load. |

## How it connects

- Builds on the tokenizer's conversation rendering (§02), packing (§03), model (§04-§06), optimizer (§07), loop (§08), checkpointing (§09), evaluation (§10) and engine (§12).
- The tool-call format it teaches is the one the engine executes at inference time.
- RL checkpoints are saved under `chatrl_checkpoints` and loaded by the same `load_model` from §09.

## Not confirmed

None.
