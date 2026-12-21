# 11. Sampling: turning a model into text

> Scope: `GPT.generate` in `model.py`, `sample.py` (nanoGPT); `GPT.generate` in `nanochat/gpt.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Prompt token ids"] --> B["Crop to block_size if too long"]
    B --> C["Forward pass over the whole sequence"]
    C --> D["Take logits at the last position"]
    D --> E["Divide by temperature"]
    E --> F{"top_k set?"}
    F -->|Yes| G["Keep the k largest, set the rest to -inf"]
    F -->|No| H["Keep all"]
    G --> I["Softmax to probabilities"]
    H --> I
    I --> J["Multinomial draw"]
    J --> K["Append the new token"]
    K --> L{"Enough tokens?"}
    L -->|No| B
    L -->|Yes| M["Decode ids back to text"]
```

```mermaid
sequenceDiagram
    participant S as Sampler
    participant M as Model
    participant R as RNG
    S->>M: forward(ids[:, :t])
    M-->>S: logits for t positions
    S->>S: keep logits[:, -1, :]
    S->>S: divide by temperature
    S->>S: top-k mask
    S->>S: softmax
    S->>R: multinomial(probs)
    R-->>S: one token id
    S->>S: append to ids
    Note over S,M: repeat T times, each one a full forward
```

## What this part does

Generation is a loop with a model in the middle: predict a distribution for the next token, pick one, append it, repeat.

- Input: a list of prompt ids, a number of new tokens, temperature, optional top-k.
- Output: the extended id sequence (nanoGPT returns it; nanochat yields tokens one at a time).

Both implementations are deliberately naive: no KV cache. Every step re-runs the full prefix. That is wasteful but simple, and it is why nanochat also has the `Engine` (§12).

## File map

| Path | What it is |
| - | - |
| `model.py` `GPT.generate` | The no-grad sampling loop with temperature and top-k. |
| `sample.py` | Loads a checkpoint or GPT-2, encodes a prompt, calls generate, decodes. |
| `nanochat/gpt.py` `GPT.generate` | A generator version, batch size 1, seeded RNG. |
| `nanochat/engine.py` `sample_next_token` | The batched sampler used by the engine. |

## How it works, step by step

### 1. nanoGPT: the loop

```python
for _ in range(max_new_tokens):
    idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
    logits, _ = self(idx_cond)
    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')
    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples=1)
    idx = torch.cat((idx, idx_next), dim=1)
```

- The crop is required: the position embedding table only has `block_size` rows. The model keeps only the last `block_size` tokens, so it loses the oldest context and keeps the newest.
- `self(idx_cond)` returns logits for every position, but only `[:, -1, :]` is used. Inside `forward`, the no-target branch already projects only the last position, so the big tensor is never made (§06).
- Temperature is a divisor on logits. Below 1 the distribution sharpens; above 1 it flattens. A value of 0 would divide by zero, so this loop is meant for a positive temperature (nanochat's version handles 0 as greedy).
- top-k: sort, take the k-th value, and set everything smaller to `-inf`. After softmax those entries are exactly 0, so `multinomial` can never pick them.
- The whole function is decorated with `@torch.no_grad()`.

### 2. sample.py: the driver

- `init_from` is `resume` (read `out_dir/ckpt.pt`) or a GPT-2 name.
- The `_orig_mod.` prefix is stripped, exactly as in training (§09).
- The prompt can be a literal string or `FILE:path`, in which case the file is read.
- Encoding: if the dataset has `meta.pkl`, use its `stoi`; otherwise assume GPT-2 BPE from tiktoken, with `<|endoftext|>` allowed as a special.
- `x = torch.tensor(start_ids)[None, ...]` adds the batch dimension.
- For each of `num_samples`, call `generate` and print the decoded result with a separator. Each call starts again from the same prompt, so the samples differ only because of the random draw.

### 3. nanochat: a generator

```python
@torch.inference_mode()
def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
    rng = torch.Generator(device=device); rng.manual_seed(seed)
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    for _ in range(max_tokens):
        logits = self.forward(ids)[:, -1, :]
        if top_k: v, _ = torch.topk(logits, min(top_k, logits.size(-1))); logits[logits < v[:, [-1]]] = -inf
        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
        else:
            next_ids = torch.argmax(logits, dim=-1, keepdim=True)
        ids = torch.cat((ids, next_ids), dim=1)
        yield next_ids.item()
```

Differences from nanoGPT:

- It yields one token at a time, so a caller can stream.
- Temperature 0 means greedy (`argmax`), which nanoGPT's version cannot do.
- An explicit `torch.Generator` makes sampling reproducible from the seed, independent of global RNG state.
- top-k is applied *before* the temperature division here, whereas nanoGPT divides first. With a positive temperature the ordering is the same, so the selected set is identical. It is only a difference in code order.

### 4. Why this is slow

At step `t` the model processes `t` tokens to produce one. Total work is proportional to `1 + 2 + ... + T`, that is `O(T^2)` for a sequence of length T. The KV cache fixes this by keeping the keys and values of old tokens: the model then processes one new token per step. That is what the engine does (§12). This naive path stays because it is short, obviously correct, and useful as a reference for the cached engine (the `__main__` block of `engine.py` compares the two outputs).

### 5. What temperature does, exactly

The model produces logits `z`. Softmax with temperature is:

```text
p_i = exp(z_i / T) / sum_j exp(z_j / T)
```

- `T = 1`: the model's own distribution.
- `T < 1`: divide by a fraction, so differences between logits grow, and the largest `p` moves toward 1. Sharper, more repetitive.
- `T > 1`: differences shrink, the distribution flattens toward uniform. More diverse, more mistakes.
- `T → 0`: the largest logit wins with probability 1, which is `argmax`. The limit is why nanochat's `if temperature > 0` branch falls back to `argmax`.

nanoGPT divides the logits and always calls `multinomial`, so `temperature=0` gives a division by zero, then `inf`/`nan`, then a `multinomial` error or garbage. Use a small positive value there.

### 6. top-k details

```python
v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
logits[logits < v[:, [-1]]] = -float('Inf')
```

- `topk` returns the k largest values in sorted order, so `v[:, -1]` is the k-th largest, the threshold.
- Everything below the threshold becomes `-inf`. After softmax those entries are `exp(-inf) = 0`.
- Ties at the threshold are all kept, so the number of surviving tokens can be slightly more than k.
- `min(top_k, vocab)` makes `top_k > vocab` safe.
- `top_k = 0` is falsy in nanochat (`if top_k is not None and top_k > 0`), so it disables truncation. In nanoGPT `top_k=None` disables it.

Order does not matter for the selected set: top-k is a threshold on the logits, and dividing by a positive temperature preserves their order. nanochat masks before dividing, nanoGPT after; the surviving tokens are the same, and the probabilities after softmax are identical.

### 7. Reproducibility

nanoGPT uses the global RNG, seeded once in `sample.py` (`torch.manual_seed(seed)`), so the sequence of samples depends on every other random call in the process.

nanochat creates its own generator:

```python
rng = torch.Generator(device=device)
rng.manual_seed(seed)
...
torch.multinomial(probs, 1, generator=rng)
```

This is isolated from the global state: two runs with the same seed and the same model produce the same tokens, no matter what else ran. When `temperature == 0` there is no draw at all, so the generator is not even created.

### 8. The reference test

The `__main__` block of `engine.py` is a test: it generates 64 tokens with `model.generate` and with `Engine.generate`, both at temperature 0, and prints both. The comment says the goal is to check that the naive and cached paths agree. It also prints the time of each, which shows the speedup.

This is the right way to trust a KV cache: compare against the slow path on the same prompt, token by token.

### 9. The engine's sampler: the same math, done cheaper

`sample_next_token` in `engine.py` is the batched sampler the engine uses:

```python
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    assert temperature >= 0.0
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=rng)
```

It is the same distribution as the naive loop, computed differently:

- `topk` returns both the values and their positions in the full vocabulary.
- The softmax runs over `k` numbers, not over the whole vocabulary. The other entries would be `exp(-inf) = 0`, so they change nothing.
- The draw happens in the small space, and `gather` maps the chosen position back to the real token id.

So the top-k branch never touches the full `(B, vocab)` probability tensor. It is both faster and less memory.

Two small differences from `GPT.generate`:

- It asserts `temperature >= 0`, so a negative value fails loudly instead of doing something odd.
- Temperature 0 returns `argmax` before anything else, the same branch as the generator, just earlier.

### 10. Four samplers in one codebase

| Sampler | Where | Batch | Cache | RNG | T = 0 |
| - | - | - | - | - | - |
| `GPT.generate` | `model.py` (nanoGPT) | B | none | global | no guard |
| `GPT.generate` | `nanochat/gpt.py` | 1 | none | own generator | `argmax` |
| `sample_next_token` | `nanochat/engine.py` | B | none | passed in | `argmax` |
| `Engine.generate` | `nanochat/engine.py` | B rows | KV cache | passed in | `argmax` |

They share one idea: logits, temperature, optional top-k, softmax, draw. What changes is only the plumbing around it. The first two are teaching code. The last two are what the chat and RL scripts actually run (§14).

### 11. Where the naive loop wastes memory

The `O(T^2)` compute is only half of it. Look at what `forward` returns each step.

In nanoGPT, when there is no target, `forward` projects only the last position:

```python
logits = self.lm_head(x[:, [-1], :])  # (B, vocab)
```

The comment in the code says this is to keep the big tensor small during inference.

In nanochat, `forward` always projects every position:

```python
logits = self.lm_head(x)            # (B, T, padded_vocab)
logits = logits[..., :vocab_size]
logits = logits.float()             # fp32 for the softcap and loss
logits = softcap * torch.tanh(logits / softcap)
```

The source itself flags this: `# (B, T, padded_vocab_size) <- very big tensor, large amount of memory`. For a 2000-token prompt, that is 2000 x 32k floats, about 256 MB in fp32, allocated and thrown away at every step, while `generate` uses only `[:, -1, :]`.

The engine avoids the waste a different way: with the KV cache it feeds one token at a time, so `T` is 1 and the tensor is tiny (§12).

### 12. A tiny numeric example

Take logits `[2, 1, 0]`:

| Temperature | Probabilities | Reading |
| - | - | - |
| 0.5 | 0.867, 0.117, 0.016 | Sharp: the best token dominates. |
| 1.0 | 0.665, 0.245, 0.090 | The model's own distribution. |
| 2.0 | 0.506, 0.307, 0.186 | Flat: much more likely to pick the second or third. |

The gaps between logits are divided by `T`, so a small `T` magnifies them and a large one shrinks them. The order never changes: only the shape does.

### 13. The tokenizer boundary in the chat CLI

`chat_cli.py` shows how sampling becomes a conversation:

- The conversation is one growing token list, starting `[bos]`.
- Each user turn appends `user_start`, the encoded text, `user_end`, and then `assistant_start`.
- It calls `engine.generate(conversation_tokens, num_samples=1, max_tokens=256, temperature, top_k)`.
- For each yielded token it calls `tokenizer.decode([token])` and prints the text immediately, so the answer streams.

Two consequences:

- The last token is forced to be `assistant_end`. If generation stopped because of `max_tokens`, the end marker is appended anyway, so the next turn starts from a well-formed conversation.
- Each call builds a fresh KV cache for the whole conversation. Nothing is cached across turns, so every turn re-reads the whole history. The cache saves work inside one answer, not between answers. A cross-turn cache would be a real optimization, and the code does not do it.

The per-token decode is the `tiktoken` encoding's decode of one id. Since the vocabulary is byte-level BPE (`tokenizer.py` builds it from `rustbpe` merges and wraps it in `tiktoken.Encoding`), a token can hold only part of a multi-byte character. Printing each token separately can then show a replacement character for a moment before the next token completes the character. This is the usual behaviour of per-token streaming and is why many chat UIs buffer a few bytes before printing.

## Key data structures

| Thing | Meaning |
| - | - |
| `idx` | `(B, T)` int64, grows by one column per step. |
| `idx_cond` | The last `block_size` columns of `idx`. |
| `logits` | `(B, vocab)` after taking the last position. |
| `probs` | The same shape, after softmax. |
| `rng` (nanochat) | A seeded `torch.Generator` on the model's device. |

## Pseudocode

Simplified sampler:

```python
for _ in range(max_new_tokens):
    cond = ids[:, -block_size:]
    logits = model(cond)[:, -1, :] / temperature
    if top_k:
        kth = topk(logits, top_k).values[:, -1:]
        logits = where(logits < kth, -inf, logits)
    ids = cat(ids, multinomial(softmax(logits), 1), dim=1)
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `num_samples` | `sample.py` | How many independent completions to print. |
| `max_new_tokens` | `sample.py`, `generate` | Length cap. |
| `temperature` | both | Sharpness. 0 = greedy in nanochat. |
| `top_k` | both | Truncation. `None` or 0 disables it. |
| `seed` | `sample.py`, nanochat | Reproducibility. |
| `out_dir`, `init_from`, `start` | `sample.py` | Which model, and what prompt. |

## How it connects

- Uses the model from §06.
- Complements the cached engine (§12), which reuses the same sampling math.
- The chat and RL scripts generate with the engine, not with this loop (§14).

## Not confirmed

- The split multi-byte character when the chat CLI prints one token at a time is a property of byte-level BPE plus `tiktoken` decode; it was reasoned from the code, not reproduced with a non-ASCII prompt in a run.
