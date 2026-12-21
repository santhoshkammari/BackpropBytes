# 10. Evaluation and metrics

> Scope: `estimate_loss` in `train.py` (nanoGPT); `nanochat/loss_eval.py`, `nanochat/core_eval.py`, `scripts/base_eval.py`, `scripts/chat_eval.py`, `scripts/tok_eval.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Validation data"] --> B{"Metric"}
    B -->|"Mean loss"| C["nanoGPT estimate_loss: eval_iters batches, mean of loss.item"]
    B -->|"Bits per byte"| D["Per-token loss times bytes of the target token"]
    D --> E["Sum nats and sum bytes across ranks"]
    E --> F["bpb = nats / ln2 times bytes"]
    B -->|"CORE accuracy"| G["Render few-shot prompts per task type"]
    G --> H["Tokenize, find the continuation span"]
    H --> I["Forward once, loss per position"]
    I --> J{"Task type"}
    J -->|"multiple choice or schema"| K["Pick the option with lowest mean loss"]
    J -->|"language modeling"| L["Compare argmax with the continuation"]
    K --> M["Per-rank stride, all_reduce the correctness vector"]
    L --> M
    M --> N["Center by the random baseline and average"]
    B -->|"Chat quality"| O["Generate with the Engine, score each task"]
```

```mermaid
sequenceDiagram
    participant E as base_eval
    participant T as evaluate_task
    participant R0 as rank 0
    participant R1 as rank 1
    E->>T: model, data, task_meta
    T->>T: correct = zeros(len(data))
    T->>R0: examples 0, 2, 4, ...
    T->>R1: examples 1, 3, 5, ...
    R0->>R0: render, tokenize, forward, score each
    R1->>R1: render, tokenize, forward, score each
    R0->>T: fill correct[idx]
    R1->>T: fill correct[idx]
    T->>T: all_reduce(SUM), mean
    T-->>E: accuracy for this task
```

## What this part does

Evaluation answers one question: is the model getting better in a way that matters? There are three levels, and each repo implements the ones it needs.

- nanoGPT: mean cross-entropy on held-out batches.
- nanochat: bits per byte (tokenizer-independent loss), CORE (in-context-learning accuracy), and chat scores (generation quality).
- Both: the number is logged during training, so the curve is visible.

## File map

| Path | What it is |
| - | - |
| `train.py` `estimate_loss` | No-grad mean loss over `eval_iters` batches, train and val. |
| `nanochat/loss_eval.py` | `evaluate_bpb`, the byte-normalized loss. |
| `nanochat/core_eval.py` | Prompt rendering, sequence batching, per-example scoring for CORE. |
| `scripts/base_eval.py` | CLI for CORE, bpb and samples; downloads the eval bundle. |
| `scripts/chat_eval.py` | Chat tasks: ARC, MMLU, GSM8K, HumanEval via the engine. |
| `scripts/tok_eval.py` | Tokenizer quality: compression ratio, round trip. |
| `scripts/infer_bench.py` | Throughput and memory benchmarks for inference. |

## How it works, step by step

### 1. nanoGPT: the plain mean

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
```

Three habits worth copying: `no_grad` saves memory, `model.eval()` turns off dropout, and `model.train()` restores it at the end. The mean over 200 batches is a much quieter number than a single batch.

The unit is nats per token, which depends on the tokenizer. Two models with different vocabularies cannot be compared with it.

### 2. nanochat: bits per byte

`evaluate_bpb(model, batches, steps, token_bytes)` fixes exactly that comparability problem.

- The model returns per-token losses (`loss_reduction='none'`).
- `token_bytes[y]` is the byte length of each target token. It is 0 for special tokens.
- Nats are summed only where the token has bytes. Bytes are summed over valid targets. Targets of -1 (masked) are skipped with `torch.where`.
- Both sums are `all_reduce`d across ranks.
- `bpb = total_nats / (ln(2) * total_bytes)`.

Because it divides by real bytes, a 32K tokenizer and a 50K tokenizer produce the same number for the same text. That is why the nanochat leaderboard compares `val_bpb` across runs.

### 3. nanochat: CORE

CORE is the DCLM benchmark: a set of in-context-learning tasks, each scored by accuracy, then centered by a random baseline and averaged.

`core_eval.py` handles three task shapes:

- **multiple_choice**: same prompt prefix, different answer choices. Render one prompt per choice; the continuation starts at the common prefix.
- **schema**: different contexts, same continuation. The continuation is the common suffix.
- **language_modeling**: two prompts, with and without the continuation. The continuation span is the difference.

For each example:

1. Pick `num_fewshot` other examples with `random.Random(1234 + idx)` so the choice is deterministic and does not include the item itself.
2. Render the prompts with a Jinja template.
3. Tokenize with BOS prepended, and find `start`/`end` indices for the answer span (`find_common_length` on the left or right).
4. Truncate from the left if the model has a max length, shifting the indices.
5. One forward pass over the stacked batch. `forward_model` rolls the input left by one to get targets, computes per-position cross-entropy, and sets the last column to NaN.
6. Score: for MC and schema, take the mean loss over the answer span per option and pick the minimum; for LM, check that argmax predictions equal the continuation exactly.

`evaluate_task` gives each rank a strided slice of the examples, fills a `correct` vector, then `all_reduce`s it and takes the mean. So 8 GPUs evaluate 8 different examples at a time and the result is exact.

`base_eval.py` downloads `eval_bundle.zip` from S3 once, reads `core.yaml` for the task list and `eval_meta_data.csv` for the random baselines, and reports both raw and centered accuracy. The centered value is `(acc - baseline) / (1 - baseline)`, so 0 means random guessing and 1 means perfect.

### 4. nanochat: chat evaluation

`chat_eval.py` runs the tasks of §14 through the `Engine` (§12):

- ARC and MMLU are categorical: the model should answer with one letter.
- GSM8K is generative with tool use.
- HumanEval executes the generated code (`nanochat/execution.py`).

The aggregate is ChatCORE: the mean of centered accuracies, with baselines 0.25 for the multiple-choice tasks and 0 for GSM8K and HumanEval.

### 5. nanochat: tokenizer and inference benchmarks

- `tok_eval.py` measures compression (characters per token) and checks that decode(encode(text)) equals text.
- `infer_bench.py` measures prefill and decode throughput and memory, which is where `estimate_decode_flops` and `kv_bytes_per_token` from `gpt.py` are used (§13).

### 6. Three task shapes, three ways to find the answer span

CORE has three kinds of tasks, and the code finds the scored span differently for each:

| Task type | What varies between prompts | What is the same | How the span is found |
| - | - | - | - |
| `multiple_choice` | The choice at the end | The whole prefix | Longest common **prefix** across the prompts |
| `schema` | The context at the start | The continuation | Longest common **suffix** |
| `language_modeling` | Nothing: two prompts, with and without the answer | The prefix | Length of the shorter prompt |

`find_common_length(token_sequences, direction)` walks from the left or the right and returns the first index where the sequences disagree. For MC, every prompt shares a prefix and then differs by choice, so the span starts at the common length and ends at each prompt's end. For schema, the contexts differ but the answer is the same, so the span is the common suffix: `start = end - suffix_length`.

The LM case asserts that the prompt without the continuation is an exact token prefix of the prompt with it. It then evaluates only the longer one, with the span from the shorter length to the longer.

### 7. The forward trick: roll, cross-entropy, NaN

`forward_model` avoids passing targets at all:

```python
outputs = model(input_ids)
target_ids = torch.roll(input_ids, shifts=-1, dims=1)
losses = cross_entropy(outputs.view(B*T, -1), target_ids.view(B*T), reduction='none').view(B, T)
losses[:, -1] = float('nan')
predictions = outputs.argmax(dim=-1)
```

`roll(-1)` shifts the sequence left, so position `i` holds token `i+1`. That is exactly the autoregressive target. The last column has no next token, so it is set to NaN to make it unusable by accident.

Two index consequences:

- `predictions[i]` is the model's guess for `input_ids[i+1]`.
- `losses[i]` is the loss of predicting `input_ids[i+1]` from position `i`.

That is why the span code uses `losses[i, si-1:ei-1]` and `predictions[0, si-1:ei-1]`: the answer tokens `si..ei-1` are predicted at positions `si-1..ei-2`.

### 8. Truncation from the left

If the model declares `max_seq_len`, a long prompt is cut:

```python
if len(t) > max_tokens:
    num_to_crop = len(t) - max_tokens
    t = t[-max_tokens:]          # keep the END of the prompt
    s -= num_to_crop            # shift the span indices
    e -= num_to_crop
    assert s >= 0 and e >= 0
```

Keeping the end is right for these tasks: the few-shot examples are early, but the question and the answer span are at the end. The asserts catch the case where the answer itself would be cut away.

Padding is on the right with BOS, which is safe because the loss at padding positions is never read: the span indices point before it.

### 9. Centering, and what it means

Raw accuracy is misleading: some tasks are 4-way choice (25% by guessing), some are open-ended. Centering fixes the scale:

```text
centered = (accuracy - random_baseline) / (1 - random_baseline)
```

- 0 means the model is at chance.
- 1 means perfect.
- Negative means worse than chance.

The baselines come from `eval_meta_data.csv` in the eval bundle, measured by evaluating random models. CORE is the mean over tasks. `base_eval.py` prints both raw and centered, and stores per-task values in `centered_results`.

ChatCORE does the same for chat tasks, with fixed baselines: 0.25 for ARC and MMLU (4-way choice), 0 for GSM8K and HumanEval (no credit for guessing).

### 10. What each metric cannot see

| Metric | Sees | Cannot see |
| - | - | - |
| Mean loss | How well the model fits held-out text | Whether it can follow instructions; depends on tokenizer |
| bpb | The same, comparable across tokenizers | Anything about generation |
| CORE | In-context learning on standardized tasks | Long-form quality, tool use, conversation |
| ChatCORE | Task accuracy with chat formatting and tools | Human preference, tone, safety |

This is why nanochat reports all of them: each one covers a blind spot of the others.

## Key data structures

| Thing | Meaning |
| - | - |
| `token_bytes` | `int32 (vocab,)`, 0 for specials, else the raw byte length of the token. |
| `total_nats`, `total_bytes` | Accumulators for bpb, all-reduced at the end. |
| `correct` (CORE) | `float32 (num_examples,)`, filled per rank, all-reduced, averaged. |
| `results['centered_results']` | Per-task centered accuracy dict from `base_eval.py`. |

## Pseudocode

Simplified bpb:

```python
nats, nbytes = 0.0, 0
for _ in range(steps):
    x, y = next(batches)
    loss = model(x, y, loss_reduction="none").view(-1)
    y = y.view(-1)
    valid = y >= 0
    nb = where(valid, token_bytes[where(valid, y, 0)], 0)
    nats += (loss * (nb > 0)).sum()
    nbytes += nb.sum()
all_reduce(nats); all_reduce(nbytes)
return nats / (log(2) * nbytes)
```

Simplified CORE example:

```python
prompts = render(task_type, item, fewshot)
tokens, starts, ends = batch(prompts)
losses, preds = forward(model, stack(tokens))
if task_type == "language_modeling":
    ok = all(preds[si-1:ei-1] == tokens[si:ei])
else:
    ok = argmin([losses[i, s-1:e-1].mean() for i, (s, e) in enumerate(zip(starts, ends))]) == item["gold"]
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `eval_interval`, `eval_iters` | nanoGPT | Frequency and precision of the loss estimate. |
| `--eval-every`, `--eval-tokens` | nanochat | bpb frequency and token budget. |
| `--core-metric-every`, `--core-metric-max-per-task` | nanochat | CORE frequency and examples per task. |
| `--chatcore-every`, `--chatcore-max-cat`, `--chatcore-max-sample` | `chat_sft.py` | Chat evaluation controls. |
| `eval_only` | nanoGPT | Exit after the first evaluation. |

## How it connects

- Reads the model (§06) and data (§03).
- Uses the engine for generation-based tasks (§12) and the tasks of §14.
- Depends on `token_bytes` from the tokenizer (§02).
- Runs inside the training loop (§08) and decides which checkpoint is best (§09).

## Not confirmed

None.
