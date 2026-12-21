# 12. The inference engine: KV cache, batched rows, tool use

> Scope: `nanochat/engine.py`, the `kv_cache` branches in `nanochat/gpt.py`, and the KV cache fallback in `nanochat/flash_attention.py` (nanochat). Source: nanochat commit 92d63d4.

## In one picture

```mermaid
sequenceDiagram
    participant U as Caller
    participant E as Engine.generate
    participant M as GPT.forward
    participant C as KVCache
    U->>E: prompt token ids
    E->>C: allocate cache for 1 row of prompt length
    E->>M: forward prompt with cache
    M->>C: write k v for every layer, advance after last layer
    M-->>E: logits at last position
    E->>E: expand logits to num_samples rows
    E->>C: allocate decode cache and copy the prompt rows
    loop until done
        E->>E: sample one token per row
        E->>E: override with forced tokens, run tool if needed
        E-->>U: yield token column and mask
        E->>M: forward one token per row with cache
        M->>C: append k v, advance
        M-->>E: next logits
    end
```

```mermaid
stateDiagram-v2
    [*] --> Text
    Text --> PythonBlock: token is python_start
    PythonBlock --> PythonBlock: collect expression tokens
    PythonBlock --> ForcedOutput: token is python_end and result exists
    PythonBlock --> Text: token is python_end and no result
    ForcedOutput --> ForcedOutput: emit output_start, result, output_end
    ForcedOutput --> Text: forced queue empty
    Text --> [*]: token is assistant_end or bos
```

## What this part does

The naive loop (§11) recomputes the whole prefix for every token. The engine keeps the keys and values instead, so each step is one token per row. It also runs several samples at once and adds a small tool-use state machine.

- Input: prompt ids, `num_samples`, `max_tokens`, `temperature`, `top_k`, `seed`.
- Output: a stream of `(token_column, token_masks)`, one list per row per step.

## File map

| Path | What it is |
| - | - |
| `nanochat/engine.py` `KVCache` | Pre-allocated K and V tensors plus per-row lengths. |
| `nanochat/engine.py` `Engine.generate` | Prefill, cache clone, main loop, tool logic. |
| `nanochat/engine.py` `generate_batch` | Non-streaming wrapper that collects rows until terminal tokens. |
| `nanochat/engine.py` `RowState` | Per-row tokens, forced queue, python block state, done flag. |
| `nanochat/engine.py` `sample_next_token` | Batched temperature and top-k sampling. |
| `nanochat/engine.py` `use_calculator` | Safe arithmetic and `.count()` evaluator with a timeout. |
| `nanochat/gpt.py` `GPT.forward` | Reads `kv_cache.get_pos()`, writes the smear state. |
| `nanochat/gpt.py` `CausalSelfAttention.forward` | Calls `flash_attn_with_kvcache` and advances the cache. |
| `nanochat/flash_attention.py` | SDPA fallback that emulates the in-place cache update. |
| `tests/test_engine.py` | Tests prefill, forced tokens and tool use. |

## How it works, step by step

### 1. The cache layout

```python
self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, ...)
self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, ...)
self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, ...)
```

- Layout is `(n_layers, B, T, H_kv, D)`, which is what FA3's `flash_attn_with_kvcache` wants.
- `get_layer_cache(i)` returns views for one layer, so the model passes the same object down and each layer writes its own slice.
- `cache_seqlens` is `int32` because FA3 requires it. It is a tensor, and `advance` adds to every row at once.
- `get_pos()` reads row 0 as a Python int. This assumes every row is at the same position, which holds because all rows advance together.
- `advance(T)` adds T to every row. It is called once, by the last layer.

### 2. Prefill, then clone

The engine first runs the prompt through the model with a cache of batch size 1 and sequence length `len(prompt)`. It takes the last logits and expands them to `num_samples` rows.

Then it allocates a second cache of batch size `num_samples` and length `len(prompt) + max_tokens` (or `sequence_len`), and calls `kv_cache_prefill.prefill(...)`, which copies the prompt K and V into every row and sets all lengths. The smear state (the previous token's normalized embedding) is also expanded to all rows. The prefill cache is then deleted.

This is the classic trick: pay the prompt compute once, then branch into many samples.

### 3. The main loop and the row state machine

Each iteration:

1. Stop if `max_tokens` is reached or every row is completed.
2. `sample_next_token(logits, rng, temperature, top_k)` draws one token per row.
3. For each row:
   - If `forced_tokens` is non-empty, take from that queue and record mask 0. Otherwise take the sampled token and record mask 1.
   - Append the token to `current_tokens`.
   - If it is `<|assistant_end|>` or BOS, mark the row completed.
   - Tool logic: on `<|python_start|>` enter a python block and clear the expression; while inside, collect tokens; on `<|python_end|>` decode the expression, evaluate it with `use_calculator`, and if it gave a result, queue `<|output_start|>`, the result tokens, and `<|output_end|>` as forced tokens.
4. Yield `(token_column, token_masks)`.
5. Build `ids` of shape `(B, 1)` from the token column and run one forward step with the decode cache.

The mask is important for RL (§14): mask 1 means the model chose the token, mask 0 means it was forced (prompt, tool call, tool output). The RL loss trains only on mask 1.

### 4. Tool safety

`use_calculator(expr)`:

- Commas are removed.
- A pure arithmetic expression is allowed only if every character is a digit, operator, dot, parenthesis or space. `**` is rejected, to avoid huge exponents.
- Otherwise only a restricted alphabet is allowed, dangerous substrings are rejected (`__`, `import`, `exec`, `eval`, `open`, `globals`, ...), and `.count(` must be present.
- `eval` runs with `{"__builtins__": {}}` and a `SIGALRM` timeout of 3 seconds.

It is a small sandbox, not a full one. The code says so implicitly by the length of the deny list.

### 5. How the cache changes the model forward

In `GPT.forward`:

```python
T0 = 0 if kv_cache is None else kv_cache.get_pos()
cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]
```

So the new token is rotated at its absolute position, even though the tensor has only one row.

In attention, the cache branch calls `flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=..., causal=True, window_size=...)`. FA3 appends the new K/V and attends over the prefix. The SDPA fallback does the same by hand: write `k`/`v` at `pos:pos+T_new`, then attend over `k_cache[:, :pos+T_new]` with an explicit mask.

### 6. generate_batch

`generate_batch` wraps the stream: it keeps a result list per row, appends non-terminal tokens with their masks, and stops when all rows are completed. Terminal tokens are dropped. That is what every chat and RL script calls.

### 7. Cache memory, with numbers

The cache is two tensors of shape `(n_layers, B, T, n_kv_head, head_dim)`. For one row, one token of cache costs:

```text
n_layers * 2 * n_kv_head * head_dim * itemsize
```

which is exactly `kv_bytes_per_token()` (§13). With 12 layers, 6 KV heads, head_dim 128 and bf16 (2 bytes): `12 * 2 * 6 * 128 * 2 = 36,864` bytes per token per row, or 36 KiB. A 2048-token context is 72 MiB per row. Eight rows is 576 MiB. That is why `num_samples` and `max_tokens` are real memory knobs, and why GQA and sliding windows matter.

FA3's layout `(B, T, H, D)` is the model's natural layout, so no transpose is needed on the way in or out. The older FA2 layout was `(B, H, T, D)`, which is why the code comments call this out.

### 8. Prefill and clone, exactly

```python
kv_cache_prefill = KVCache(batch_size=1, seq_len=len(prompt), ...)
logits = model.forward(prompt[None], kv_cache=kv_cache_prefill)[:, -1, :]
logits = logits[:, -1, :].expand(num_samples, -1)
kv_cache_decode = KVCache(batch_size=num_samples, seq_len=len(prompt) + max_tokens, ...)
kv_cache_decode.prefill(kv_cache_prefill)
del kv_cache_prefill
```

`KVCache.prefill(other)` asserts that the destination is empty, that layer/head shapes match, and that the destination is at least as long. It copies `other.k_cache[:, :, :pos]` into every destination row, fills `cache_seqlens` with `pos`, and expands the saved smear embedding `(1, 1, C)` to `(num_samples, 1, C)`.

Three things are cloned: keys, values, and the smear state. Forget the third and every row after the prompt would smear against row 0's last embedding.

`expand` does not copy: it creates a view with stride 0 on the new dimension. That is fine for the logits, which are only read by the sampler before being replaced.

### 9. The row state machine, step by step

For each step and each row:

1. If `forced_tokens` is non-empty, pop from it and record mask 0. Else use the sampled token and record mask 1.
2. Append the token to `current_tokens`.
3. If it is `<|assistant_end|>` or BOS, mark the row completed. A completed row still gets forwarded (the batch is rectangular), but its output is ignored by `generate_batch`.
4. If it is `<|python_start|>`, set `in_python_block` and clear the expression.
5. If it is `<|python_end|>` and inside a block: leave the block, decode the expression, evaluate it, and if there is a result, queue `output_start`, the result tokens, and `output_end` as forced tokens.
6. Else, if inside the block, append the token to the expression.

The expression is the model's own text between the markers, decoded with the tokenizer. The result is encoded again with the same tokenizer. So the tool round trip is text → evaluate → text → tokens.

### 10. The calculator sandbox

`use_calculator` has two modes:

- Pure arithmetic: every character must be in `0123456789*+-/.() `, and `**` is rejected. Then `eval` with no builtins and a 3-second `SIGALRM` timeout.
- String operations: characters limited to letters, digits, quotes, `()._ `, a deny list of dangerous substrings (`__`, `import`, `exec`, `eval`, `open`, `globals`, ...), and `.count(` must appear.

The arithmetic check is a whitelist, which is stronger than the deny list. `**` is excluded because `9**9**9` would hang or exhaust memory before the timeout could matter. The string mode is a deny list, and deny lists are weaker by nature; the code keeps it to `.count()` only, which narrows the surface a lot.

`eval_with_timeout` catches every exception and returns `None`, so a bad expression simply produces no tool output. The model then continues without the result.

### 11. generate_batch: terminal tokens and masks

`generate_batch` consumes the stream and returns `(results, masks)` per row:

- Each row starts as a copy of the prompt.
- A token is appended only if the row is not completed and the token is not terminal.
- Terminal tokens (`assistant_end`, BOS) are dropped, and the row is marked completed.
- The loop stops early when all rows are done, instead of waiting for `max_tokens`.

The mask list runs parallel to the tokens: 0 for the prompt and for forced tokens, 1 for sampled ones. In SFT the mask comes from the tokenizer's conversation renderer (§02); in RL it comes from here. Either way the loss is computed only where mask is 1, so the model is never trained to imitate its own tool output.

## Key data structures

| Thing | Fields / meaning |
| - | - |
| `KVCache` | `k_cache`, `v_cache`, `cache_seqlens`, `prev_embedding`, `n_layers`, `n_heads`, `head_dim`, `max_seq_len`. |
| `RowState` | `current_tokens`, `forced_tokens` (deque), `in_python_block`, `python_expr_tokens`, `completed`. |
| Token column | One int per row, the token chosen this step. |
| Token mask | One int per row: 1 sampled, 0 forced. |

## Pseudocode

Simplified engine:

```python
pre = KVCache(B=1, T=len(prompt)); logits = model(prompt, kv_cache=pre)[:, -1]
logits = logits.expand(num_samples, -1)
cache = KVCache(B=num_samples, T=len(prompt) + max_tokens); cache.prefill(pre)
rows = [RowState(prompt) for _ in range(num_samples)]
for step in range(max_tokens):
    next_ids = sample(logits, rng, temperature, top_k)
    column, masks = [], []
    for i, row in enumerate(rows):
        forced = row.forced_tokens
        tok = forced.popleft() if forced else next_ids[i]
        masks.append(0 if forced else 1); column.append(tok)
        row.update(tok, engine=self)      # terminal check, tool handling
    yield column, masks
    logits = model(tensor(column)[:, None], kv_cache=cache)[:, -1]
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `num_samples` | `Engine.generate` | Rows generated in parallel. |
| `max_tokens` | `Engine.generate` | Hard cap per row. |
| `temperature`, `top_k` | `Engine.generate` | Sampling. Temperature 0 = greedy. |
| `seed` | `Engine.generate` | Seeds the `torch.Generator`. |
| `--max-new-tokens`, `--num-samples`, `--temperature`, `--top-k` | `chat_rl.py` | RL rollout settings. |
| `--device-batch-size` | `chat_rl.py` | Caps rows per forward step to fit VRAM. |

## How it connects

- Depends on attention (§05) and the GPT forward (§06).
- Uses the tokenizer's special ids (BOS, assistant end, python markers) from §02.
- Powers evaluation (§10), the chat CLI, SFT sampling, and RL rollouts (§14).
- `kv_bytes_per_token()` in `gpt.py` estimates the memory this cache needs (§13).

## Not confirmed

None.
