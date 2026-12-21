# 05. Causal self-attention

> Scope: `CausalSelfAttention` in `model.py` (nanoGPT); `CausalSelfAttention`, `apply_rotary_emb`, `has_ve`, `_compute_window_sizes` in `nanochat/gpt.py`, and `nanochat/flash_attention.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["x of shape B, T, C"] --> B["Project to q, k, v"]
    B --> C["Split heads"]
    C --> D{"nanochat?"}
    D -->|Yes| E["Add value embedding with a learned gate"]
    E --> F["Rotate q and k by position RoPE"]
    F --> G["RMS normalize q and k, then scale by 1.2"]
    D -->|No| H["No rotation, no extra norm"]
    G --> I{"Training or decode?"}
    H --> I
    I -->|"Training"| J{"FA3 available and bf16?"}
    J -->|Yes| K["flash_attn_func causal plus optional window"]
    J -->|No| L["SDPA is_causal, or manual mask and softmax"]
    I -->|"Decode with KV cache"| M["flash_attn_with_kvcache, writes new k v in place"]
    K --> N["Merge heads"]
    L --> N
    M --> N
    N --> O["Output projection c_proj"]
    O --> P["Residual dropout in nanoGPT"]
```

```mermaid
flowchart LR
    subgraph S1["Query heads, n_head = 8"]
        Q0["q0"]
        Q1["q1"]
        Q2["q2"]
        Q3["q3"]
        Q4["q4"]
        Q5["q5"]
        Q6["q6"]
        Q7["q7"]
    end
    subgraph S2["KV heads, n_kv_head = 2"]
        K0["k0 v0"]
        K1["k1 v1"]
    end
    Q0 --> K0
    Q1 --> K0
    Q2 --> K0
    Q3 --> K0
    Q4 --> K1
    Q5 --> K1
    Q6 --> K1
    Q7 --> K1
```

Attention is the only place where tokens talk to each other. Everything else in a block works on one position at a time.

## What this part does

For each position, attention decides which earlier positions to look at, and mixes their information.

- Input: `x` of shape `(B, T, C)`.
- Output: `y` of shape `(B, T, C)`, the same shape, ready for the residual add.

The rule is causal: position `t` may only attend to positions `0..t`. In nanochat there is also a sliding window: some layers see only the last `N` tokens (§05.6).

## File map

| Path | What it is |
| - | - |
| `model.py` `CausalSelfAttention` | Fused QKV, SDPA or manual path, output projection. |
| `nanochat/gpt.py` `CausalSelfAttention` | Separate Q/K/V, GQA, value residual, RoPE, QK norm, window, KV cache. |
| `nanochat/gpt.py` `apply_rotary_emb` | Rotates pairs of channels by position. |
| `nanochat/gpt.py` `has_ve` | Which layers get value embeddings. |
| `nanochat/gpt.py` `_compute_window_sizes` | Turns the `window_pattern` string into `(left, right)` tuples. |
| `nanochat/flash_attention.py` | FA3 loader, SDPA fallback, KV cache fallback. |
| `tests/test_attention_fallback.py` | Checks that the SDPA path matches FA3 behavior. |

## How it works, step by step

### 1. nanoGPT: one fused projection

```python
self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # (B, nh, T, hs)
```

One matrix multiply produces Q, K and V at once. The result is split into three, then each is reshaped so the head dimension sits next to the batch dimension: `(B, n_head, T, head_size)`.

### 2. nanoGPT: two attention paths

If `torch.nn.functional.scaled_dot_product_attention` exists (PyTorch 2.0+):

```python
y = F.scaled_dot_product_attention(q, k, v, attn_mask=None,
        dropout_p=self.dropout if self.training else 0, is_causal=True)
```

SDPA picks a fused kernel (Flash Attention or a memory-efficient one) and applies the causal mask itself.

Otherwise, the manual path:

```python
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
att = F.softmax(att, dim=-1)
att = self.attn_dropout(att)
y = att @ v
```

`self.bias` is a lower-triangular matrix of ones, registered as a buffer of shape `(1, 1, block_size, block_size)`. It is sliced to `T` so a shorter sequence still works. Adding `-inf` before the softmax gives zero probability to future tokens.

Finally, heads are merged and projected:

```python
y = y.transpose(1, 2).contiguous().view(B, T, C)
y = self.resid_dropout(self.c_proj(y))
```

The `.contiguous()` matters: after the transpose the tensor is not contiguous, and `view` requires it.

### 3. nanochat: separate projections and GQA

```python
self.c_q = Linear(n_embd, n_head * head_dim, bias=False)
self.c_k = Linear(n_embd, n_kv_head * head_dim, bias=False)
self.c_v = Linear(n_embd, n_kv_head * head_dim, bias=False)
```

With `n_head` query heads and `n_kv_head` key/value heads, the K and V tensors can be smaller. This is grouped-query attention (GQA). At inference the KV cache is smaller by the ratio `n_head / n_kv_head`. `base_train.py` sets `n_kv_head = n_head` by default, so GQA is available but not used by default.

The layout stays `(B, T, H, D)`, which is FA3's native layout, so no transpose is needed.

### 4. Value residual and the gate

In alternating layers (`has_ve`), the model keeps a second embedding table of the same tokens, sized `kv_dim`, and mixes it into V:

```python
gate = 3 * torch.sigmoid(self.ve_gate(x[..., :12]))   # (B, T, n_kv_head), range (0, 3)
v = v + gate.unsqueeze(-1) * ve
```

The gate reads only the first 12 channels of the input. Because it is input-dependent, the model can choose per token and per head how much of the raw embedding to inject. The idea comes from ResFormer-style value residuals.

### 5. RoPE and QK norm

Rotary position embedding rotates pairs of channels by an angle proportional to position:

```python
x1, x2 = x[..., :d], x[..., d:]        # two halves of the last dim
y1 = x1 * cos + x2 * sin
y2 = x1 * (-sin) + x2 * cos
```

The comment in the code notes that this rotates by `-theta`, the transpose of the textbook convention. Only the relative rotation between q and k matters, so it is functionally the same; it is kept for checkpoint compatibility.

The tables are precomputed once in `__init__` for `sequence_len * 10` positions with base 100000, stored as non-persistent buffers `cos` and `sin` of shape `(1, T, 1, head_dim/2)`. Non-persistent means they are not saved in the checkpoint; they are rebuilt at load.

After rotation, q and k are RMS-normalized with no learnable scale, then multiplied by 1.2. The comment explains the 1.2: it sharpens attention by splitting the usual scale between Q and K. It is marked as something to think through better.

### 6. Sliding window

`window_pattern` is a string of `S` and `L`, tiled over layers:

- `L` = long = full context (`sequence_len`).
- `S` = short = a quarter of the context, rounded up to a multiple of 128 (`ceil(long/4/128)*128`, so 512 for 2048).
- The last layer is always `L`, whatever the pattern says.

The result is a list of `(left, right)` tuples, `(window, 0)` for causal, `(-1, 0)` for full. The idea: most layers only need local context, so they do cheaper attention; a few layers keep the global view.

### 7. FA3 with an SDPA fallback

`flash_attention.py` tries to import Flash Attention 3 through the `kernels` package at import time:

- No CUDA: no FA3.
- On Hopper (SM 9x) it loads `varunneal/flash-attention-3`.
- Elsewhere it tries `kernels-community/flash-attn3` if it exists.

FA3 is only used when the compute dtype is bfloat16, because the Hopper kernels support bf16 and fp8 only. Otherwise the fallback `_sdpa_attention` runs.

The fallback has to reproduce windowing and KV cache behavior by hand:

- Full context, same length: plain `F.scaled_dot_product_attention(..., is_causal=True)`.
- Single query token: slice the last `window+1` keys and use `is_causal=False`.
- Otherwise: build an explicit boolean mask `col <= row` (with a row offset of `Tk - Tq` for a cached prefix), and AND it with `row - col <= window` when a window applies.

### 8. The KV cache path

During generation the model calls `flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=..., causal=True, window_size=...)`. The new k and v are appended to the cache in place, and attention runs over the whole cache. The position counter is advanced once per token, after the last layer:

```python
if self.layer_idx == kv_cache.n_layers - 1:
    kv_cache.advance(T)
```

The cache itself is §12.

### 9. Why the cost is quadratic, and what the window buys

Attention compares every query with every key. For a sequence of length `T`, there are `T x T` pairs, each a dot product of length `D`. Per head, the score and value matmuls cost about `4 * T^2 * D` FLOPs (2 for `q @ k`, 2 for `att @ v`). Doubling the context quadruples this term, while the MLP cost only doubles.

A sliding window of size `W` cuts the pairs to about `T * W`. For `W = T/4`, that is a quarter of the attention work in that layer. The pattern `SSSL` makes three of every four layers cheap and keeps one full-context layer, so the model still has a path for long-range information. This is the same idea as Longformer and Mistral's sliding-window attention.

The KV cache is also smaller for windowed layers at inference: a decode step only needs the last `W + 1` keys and values. `kv_read_bytes` in §13 accounts for exactly that.

### 10. GQA in detail

Grouped-query attention decouples the number of query heads from the number of key/value heads:

- `q`: `n_head` heads.
- `k`, `v`: `n_kv_head` heads, with `n_head % n_kv_head == 0` asserted.
- Each KV head serves `n_head / n_kv_head` query heads.

The diagram above shows the default ratio 4:1 with 8 query heads and 2 KV heads. In the code the default is `n_kv_head = n_head`, so the ratio is 1 and GQA is a no-op unless a flag changes it. The benefit is at inference: the KV cache is `n_kv_head` wide instead of `n_head`, so with a 4:1 ratio it is four times smaller. Both FA3 and SDPA accept the mismatched head counts (`enable_gqa=True` in the fallback), and repeat the KV heads internally.

The assertion is `n_kv_head <= n_head and n_head % n_kv_head == 0`. So 6 query heads with 4 KV heads is rejected.

### 11. The FA3 loader, in full

`_load_flash_attention_3()` runs once at import:

1. If CUDA is not available, return `None`.
2. Read the device's major capability.
3. Import `kernels`, with the Hugging Face progress bars disabled.
4. On Hopper (`major == 9`) load `varunneal/flash-attention-3`, which the comment says gives better results on H100.
5. Otherwise load `kernels-community/flash-attn3` only if `has_kernel` says it exists.
6. Any exception becomes `None`.

`HAS_FA3` is the result. `_resolve_use_fa3()` then decides once: an explicit override (`fa3` or `sdpa`) wins, else FA3 is used only if it is available *and* the compute dtype is bfloat16. The comment gives the reason: the Hopper kernels support bf16 and fp8 only. `USE_FA3` is fixed for the process.

The fallback is not a toy. `_sdpa_attention` handles three cases:

- Full context, `Tq == Tk`: `is_causal=True`, no mask.
- Single query token (`Tq == 1`): slice the last `window + 1` keys if a window applies, then `is_causal=False`.
- Chunked or cached with `Tq != Tk`: build an explicit boolean mask with row offset `Tk - Tq`, and AND it with `row - col <= window` for a window.

The KV fallback inserts the new k and v into the cache in place (like FA3) and assumes every row has the same position: `pos = cache_seqlens[0].item()`. That is true for the engine, which advances all rows together, but it is an assumption worth knowing.

`tests/test_attention_fallback.py` exists to check that this fallback matches FA3's semantics, which is the right way to trust a hand-written mask.

### 12. What the 1.2 scale does

The usual scaled dot-product attention divides the scores by `sqrt(D)`. nanochat instead RMS-normalizes q and k and multiplies both by 1.2. RMSNorm gives each vector unit root-mean-square, so the score magnitude no longer grows with the weight norms. The 1.2 factor then sets how peaked the softmax is: a larger factor means a sharper distribution and less averaging, a smaller one means softer. Because softmax ignores a uniform rescale of the logits, the factor is exactly a temperature change.

The comment calls it a TODO, so it is a tuned constant, not a derived one. QK norm itself is what makes training stable: it keeps the score scale controlled whatever the weights do.

## Key data structures

| Thing | Shape / fields |
| - | - |
| nanoGPT `attn.bias` | Buffer `(1, 1, block_size, block_size)`, lower triangular ones. |
| nanoGPT q, k, v | `(B, n_head, T, C // n_head)`. |
| nanochat q | `(B, T, n_head, head_dim)`. |
| nanochat k, v | `(B, T, n_kv_head, head_dim)`. |
| `cos`, `sin` | `(1, T, 1, head_dim // 2)`, dtype `COMPUTE_DTYPE`. |
| `window_sizes` | List of `(left, right)` per layer. |
| `ve_gate` | `Linear(12, n_kv_head, bias=False)` or `None`. |

## Pseudocode

Simplified manual attention:

```python
q, k, v = split(qkv(x))                    # heads into batch dim
att = q @ k.transpose(-2, -1) / sqrt(head_size)
att = att.masked_fill(causal_mask[:T, :T] == 0, -inf)
att = softmax(att, dim=-1)
y = att @ v
return out_proj(merge_heads(y))
```

Simplified nanochat attention:

```python
q = c_q(x).view(B, T, n_head, D)
k = c_k(x).view(B, T, n_kv_head, D)
v = c_v(x).view(B, T, n_kv_head, D)
if ve is not None:
    v = v + (3 * sigmoid(ve_gate(x[..., :12]))).unsqueeze(-1) * ve.view(B, T, n_kv_head, D)
q, k = rope(q, cos, sin), rope(k, cos, sin)
q, k = 1.2 * norm(q), 1.2 * norm(k)
if kv_cache is None:
    y = flash_attn(q, k, v, causal=True, window=window)
else:
    y = flash_attn_kvcache(q, k_cache, v_cache, k=k, v=v, seqlens=..., causal=True, window=window)
return c_proj(y.view(B, T, -1))
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `n_head`, `n_embd` | nanoGPT configs | Head count and width. |
| `dropout` | nanoGPT | Attention and residual dropout. |
| `n_kv_head` | nanochat `GPTConfig` | GQA ratio. Equal to `n_head` in the default run. |
| `window_pattern` | nanochat `GPTConfig`, `--window-pattern` | `L`, `SL`, `SSSL`, ... |
| `NANOCHAT_DTYPE` | nanochat `common.py` | bf16 is required for FA3; anything else falls back to SDPA. |
| `use_fast_accum` | `fp8.py` | Not attention, but the same "fused kernel" idea in the backward matmuls (§13). |

## How it connects

- Called by each `Block` (§04).
- Uses the KV cache object from the engine (§12).
- Its FLOPs are what `estimate_flops` and `estimate_mfu` count (§13).
- The SFT/RL paths reuse the same attention with different sequence lengths (§14).

## Not confirmed

- The `S` (short) window is a quarter of the context in the code (`short_window = ceil(long/4/128)*128`, and the `GPTConfig` comment says "S=short (quarter context)"), but the `--window-pattern` help text in `base_train.py` says "S=half context". The code is what runs; the help text disagrees.
- The comment next to `short_window` says `(2048 -> 768)`, but the expression gives 512 for 2048 (`2048/4 = 512`, already a multiple of 128). The comment and the code disagree.
