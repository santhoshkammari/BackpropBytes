# 06. The GPT container: forward pass, parameter count, loading

> Scope: `GPT.forward`, `get_num_params`, `crop_block_size`, `from_pretrained` in `model.py` (nanoGPT); `GPT.forward`, `num_scaling_params`, `_precompute_rotary_embeddings` in `nanochat/gpt.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["idx B x T"] --> B["Token embedding"]
    B --> C["nanoGPT: add learned position embedding"]
    C --> D["Dropout"]
    B --> E["nanochat: cast to compute dtype, rms_norm"]
    E --> F["Smear: mix previous token embedding"]
    F --> G["Save x0 for the x0 residual"]
    D --> H["Loop over blocks"]
    G --> H
    H --> I["Each block: resid lambda, attention, mlp"]
    I --> J["nanochat: subtract backout residual from halfway"]
    J --> K["Final norm"]
    K --> L{"targets given?"}
    L -->|Yes| M["lm_head on all positions, cross entropy"]
    L -->|No| N["lm_head on last position only"]
    M --> O["logits, loss"]
    N --> P["logits, None"]
```

```mermaid
sequenceDiagram
    participant T as train.py
    participant N as GPT
    participant H as Hugging Face GPT2LMHeadModel
    T->>N: GPT.from_pretrained("gpt2")
    N->>N: build GPT with vocab 50257, block 1024, bias True
    N->>N: own_state = state_dict, drop attn.bias
    N->>H: from_pretrained("gpt2")
    H-->>N: hf state dict
    N->>N: drop attn.masked_bias and attn.bias
    loop every key
        N->>N: assert shape matches
        alt key is c_attn, c_proj, c_fc or c_proj
            N->>N: transpose (Conv1D layout)
        end
        N->>N: copy into own_state
    end
    N->>N: load_state_dict
    N-->>T: model ready for finetuning
```

## What this part does

The block stack (§04, §05) is the machinery. This part is the driver around it: it turns ids into a loss, counts parameters, resizes the context, and imports OpenAI weights.

- Input: `idx (B, T)` and optional `targets (B, T)`.
- Output:
  - nanoGPT: `(logits, loss)`. `logits` is `(B, T, vocab)` in training and `(B, 1, vocab)` in inference. `loss` is `None` when no targets are given.
  - nanochat: the softcapped logits when no targets are given, else only the loss (a scalar, or per token with `loss_reduction='none'`).

## File map

| Path | What it is |
| - | - |
| `model.py` `GPT.forward` | Embedding, block loop, final norm, head, loss. |
| `model.py` `GPT.get_num_params` | Counts parameters, subtracting the position embeddings by default. |
| `model.py` `GPT.crop_block_size` | Shrinks the context length after loading a checkpoint. |
| `model.py` `GPT.from_pretrained` | Copies weights out of a Hugging Face GPT-2 model. |
| `nanochat/gpt.py` `GPT.forward` | Same idea, plus smear, x0, backout, logit softcap, KV cache. |
| `nanochat/gpt.py` `num_scaling_params` | Counts parameters per group for scaling laws. |
| `nanochat/gpt.py` `_precompute_rotary_embeddings` | Builds the cos/sin tables. |

## How it works, step by step

### 1. nanoGPT forward

```python
b, t = idx.size()
assert t <= self.config.block_size
pos = torch.arange(0, t, dtype=torch.long, device=device)
tok_emb = self.transformer.wte(idx)     # (b, t, n_embd)
pos_emb = self.transformer.wpe(pos)     # (t, n_embd), broadcast over batch
x = self.transformer.drop(tok_emb + pos_emb)
for block in self.transformer.h:
    x = block(x)
x = self.transformer.ln_f(x)
```

Then the head has two modes:

```python
if targets is not None:
    logits = self.lm_head(x)                      # all positions
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
else:
    logits = self.lm_head(x[:, [-1], :])           # last position only
    loss = None
```

The inference shortcut is a real saving: during generation only the last position's logits are needed, so the `(B, T, vocab)` tensor is never built. `x[:, [-1], :]` uses a list index to keep the time dimension, giving `(B, 1, C)`.

`ignore_index=-1` lets a caller mark targets to skip. nanoGPT's own training never uses it, but the SFT and RL code in nanochat does (§14).

### 2. Parameter count

```python
n_params = sum(p.numel() for p in self.parameters())
if non_embedding:
    n_params -= self.transformer.wpe.weight.numel()
```

Only the position embeddings are subtracted. The token embedding is counted even in "non-embedding" mode, because it is shared with the lm head and is therefore used in a matrix multiply, not just a lookup. The docstring says this explicitly.

`__init__` prints `number of parameters: %.2fM`.

### 3. Context surgery

`crop_block_size(block_size)`:

- Asserts the new size is not larger.
- Sets `config.block_size`.
- Replaces `wpe.weight` with a slice of the first `block_size` rows.
- Slices the attention mask buffer if the manual path is in use.

Why: you may load a GPT-2 checkpoint trained at 1024 and fine-tune at 256. Smaller context is faster and uses less memory. `train.py` calls it when `block_size < model.config.block_size`, then writes the new value into `model_args` so the checkpoint records the truth.

### 4. Loading GPT-2 weights

`from_pretrained(model_type, override_args)`:

1. Only `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl` are allowed. A table fixes `n_layer`, `n_head`, `n_embd` per type (12/12/768 up to 48/25/1600).
2. It forces `vocab_size=50257`, `block_size=1024`, `bias=True`, and allows only `dropout` as an override.
3. It builds a fresh `GPT`, takes its `state_dict`, and drops keys ending in `.attn.bias` (the mask buffer is not a parameter).
4. It loads the HF `GPT2LMHeadModel`, drops `.attn.masked_bias` and `.attn.bias`, and compares key counts.
5. For `attn.c_attn.weight`, `attn.c_proj.weight`, `mlp.c_fc.weight`, `mlp.c_proj.weight` it transposes: HF stores these as `Conv1D` weights with the opposite orientation. Every other tensor is copied as is, with a shape assert.

The vocab mismatch is handled by the head shape: nanoGPT pads to 50304 by default, but `from_pretrained` uses 50257 exactly, since the weights come from a 50257-row matrix.

### 5. nanochat forward

```python
T0 = 0 if kv_cache is None else kv_cache.get_pos()
cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]
x = norm(self.transformer.wte(idx).to(COMPUTE_DTYPE))
```

The rotary slice matters during decode: the single new token must be rotated by its absolute position in the cache, not by 0.

The smear step mixes the previous token's embedding into the current one, a cheap bigram:

- Training: `gate = smear_lambda * sigmoid(smear_gate(x[:, 1:, :24]))`, then `x = cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]])`.
- Prefill with cache: same, and the last embedding is saved in `kv_cache.prev_embedding`.
- Decode: one token, so `x = x + gate * kv_cache.prev_embedding`, using the saved one.

Then:

```python
x0 = x
backout_layer = n_layer // 2
for i, block in enumerate(h):
    x = resid_lambdas[i] * x + x0_lambdas[i] * x0
    ve = value_embeds[str(i)](idx) if present else None
    x = block(x, ve, cos_sin, window_sizes[i], kv_cache)
    if i == backout_layer: x_backout = x
if x_backout is not None:
    x = x - backout_lambda * x_backout
x = norm(x)
logits = lm_head(x)[..., :vocab_size].float()
logits = 15 * tanh(logits / 15)
```

- `x0` residual: every layer can add the *original* normalized embedding back. `x0_lambdas` start small and decay with depth.
- `resid_lambdas` rescale the running stream each layer, which keeps its norm under control without a norm on the residual path.
- Backout: the residual at the halfway layer is subtracted before the head. The idea is to remove low-level features so the head sees a more abstract representation.
- Logit softcap: `15 * tanh(logits/15)` bounds the logits to `(-15, 15)`. It is done in fp32 after slicing off the padded vocabulary.
- The loss uses `reduction=loss_reduction`, so callers can ask for `'none'` and get per-token losses. RL and bpb need that (§10, §14).

### 6. Parameter groups for scaling laws

`num_scaling_params()` returns a dict with `wte`, `value_embeds`, `lm_head`, `transformer_matrices`, `scalars` and `total`, and asserts the total equals `sum(p.numel())`. Different papers count embeddings differently, so nanochat keeps every convention available.

`base_train.py` uses `transformer_matrices + lm_head` as the scaling count, which the code says gives the cleanest scaling laws.

### 7. Two forward contracts

The two repos return different things from `forward`:

| Repo | With targets | Without targets |
| - | - | - |
| nanoGPT | `(logits, loss)`, logits `(B, T, vocab)` | `(logits, None)`, logits `(B, 1, vocab)` |
| nanochat | `loss` only (scalar, or `(B, T)` with `loss_reduction='none'`) | softcapped logits `(B, T, padded_vocab)` |

This matters to callers. nanoGPT's training loop ignores the logits. nanochat's RL and bpb code asks for `'none'` and uses the per-token loss as a tensor, which is why nanochat can return it directly: there is no logits tensor to keep.

nanochat's inference branch does not slice to the last position. The engine passes one token at a time during decode, so `T=1` already. During prefill it needs all positions, because the KV cache is filled from them.

### 8. The GPT-2 transpose, why it is needed

Hugging Face's GPT-2 implementation stores `c_attn`, `c_proj`, `c_fc` and `mlp.c_proj` as `Conv1D` modules. `Conv1D` computes `y = x @ W + b` with `W` of shape `(in, out)`, while `nn.Linear` computes `y = x @ W.T + b` with `W` of shape `(out, in)`. So the weights are transposed relative to each other, and `from_pretrained` transposes exactly those four key types.

Everything else (embeddings, LayerNorm, the final head) has the same orientation in both, and is copied with a shape assert. The `bias` flag must be `True` for GPT-2, because OpenAI's model has biases everywhere, while nanoGPT's default is `False`.

The count assert (`assert len(hf_sd) == len(own_state)`) catches a change in either library's key naming early, instead of a partial load.

### 9. Context cropping and the mask buffer

`crop_block_size` does three things:

```python
assert block_size <= self.config.block_size
self.config.block_size = block_size
self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
for layer in self.transformer.h:
    if hasattr(layer.attn, "bias"):
        layer.attn.bias = layer.attn.bias[:, :, :block_size, :block_size]
```

The position embedding is sliced, and the triangular mask buffer is sliced to match. Forget the second and the manual attention path indexes out of range on shorter sequences. The SDPA path does not use the buffer, but the code keeps both consistent.

`train.py` calls it only when the requested `block_size` is smaller than the checkpoint's, and then updates `model_args['block_size']` so the next checkpoint records the new truth.

### 10. Padded vocabulary, and why the head is sliced

`GPT.__init__` pads the vocabulary to a multiple of 64:

```python
padded_vocab_size = ((vocab_size + 63) // 64) * 64
```

For 32768 this is a no-op; for a 32759 vocab it would become 32768. The comment gives two reasons: DDP (tensor shapes should divide evenly) and tensor cores (multiples of 8/16 are faster). The extra rows are wasted compute, not wasted correctness, because `forward` slices `logits[..., :vocab_size]` before the loss.

The slice happens before `.float()` and the softcap, so the softcap and cross-entropy see exactly the real vocabulary. The padded rows never contribute to a gradient through the loss. They do get gradients through the embedding if a padding id is ever fed in, which it is not.

### 11. Scaling parameter counts

`num_scaling_params()` splits the count into groups and asserts the total:

| Group | What it holds |
| - | - |
| `wte` | Token embedding |
| `value_embeds` | All value embedding tables |
| `lm_head` | The untied output head |
| `transformer_matrices` | Everything in the blocks: attention and MLP |
| `scalars` | `resid_lambdas`, `x0_lambdas`, `smear_gate`, `smear_lambda`, `backout_lambda` |

`base_train.py` uses `transformer_matrices + lm_head` for the scaling law, because the code says that gives the cleanest fit. The point of the split is that different papers count embeddings differently: Kaplan excluded them, Chinchilla included them. Keeping every convention available avoids re-deriving the counts later.

## Key data structures

| Thing | Meaning |
| - | - |
| `GPTConfig` | Model shape (§04). Stored in the checkpoint metadata. |
| `model.transformer.h` | `ModuleList` of blocks. |
| `lm_head` | nanoGPT: tied. nanochat: independent `Linear`, initialized at std 0.001. |
| `model_args` (train.py) | The dict saved in the checkpoint: `n_layer`, `n_head`, `n_embd`, `block_size`, `bias`, `vocab_size`, `dropout`. |

## Pseudocode

Simplified generation-time forward:

```python
def forward(idx, targets=None):
    x = embed(idx)
    x = trunk(x)
    x = final_norm(x)
    if targets is None:
        return head(x[:, -1:, :]), None      # only the last position
    logits = head(x)
    return logits, cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1)
```

Simplified nanochat layer loop:

```python
for i in range(n_layer):
    x = resid[i] * x + x0[i] * x0
    x = x + attn(norm(x), ve[i], cos_sin, window[i], cache)
    x = x + mlp(norm(x))
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `init_from` | `train.py`, `sample.py` | `scratch`, `resume`, `gpt2*`. |
| `block_size` | `train.py` | Context; may crop a pretrained model. |
| `--head-dim` | nanochat | Forces the width to be a multiple of this, so every head has exactly this size. |
| `softcap = 15` | `nanochat/gpt.py` | Constant in the code, not a config field. |

## How it connects

- Uses the trunk from §04 and the attention from §05.
- Its parameters are split into optimizer groups in §07.
- It is driven by the training loop (§08), saved by checkpointing (§09), scored by evaluation (§10), and served by the engine (§12).

## Not confirmed

None.
