# 04. The model core: embeddings, blocks, norms and MLPs

> Scope: `model.py` `LayerNorm`, `MLP`, `Block`, `GPTConfig`, and the module tree in `GPT.__init__` (nanoGPT); `nanochat/gpt.py` `norm`, `Linear`, `MLP`, `Block`, `GPTConfig`, and the module tree in `GPT.__init__` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    subgraph S1["nanoGPT block"]
        A["x"] --> B["LayerNorm ln_1"]
        B --> C["CausalSelfAttention"]
        C --> D["add to x"]
        D --> E["LayerNorm ln_2"]
        E --> F["MLP: Linear to 4x, GELU, Linear back"]
        F --> G["add to x"]
    end
    subgraph S2["nanochat block"]
        H["x"] --> I["rms_norm no params"]
        I --> J["Attention with RoPE, QK norm, optional value embedding"]
        J --> K["add to x"]
        K --> L["rms_norm"]
        L --> M["MLP: Linear to 4x, relu squared, Linear back"]
        M --> N["add to x"]
    end
```

```mermaid
flowchart LR
    A["x, shape B T C"] --> B["LayerNorm: mean and variance over C"]
    B --> C["(x - mean) / sqrt(var + eps)"]
    C --> D["scale by weight, shift by bias"]
    D --> E["out"]
    F["x, shape B T C"] --> G["RMSNorm: no mean"]
    G --> H["x / sqrt(mean(x squared) + eps)"]
    H --> I["no scale, no shift"]
    I --> J["out"]
```

Both models are the same shape: a stack of pre-norm blocks with residual connections. The differences are in the details of each piece.

## What this part does

A GPT is a function from a sequence of token ids to a sequence of score vectors ("logits"), one per position and vocabulary entry. This part builds the smallest pieces:

- Token embedding: id to vector.
- Position information: learned embedding in nanoGPT, rotary rotation in nanochat.
- Block: attention plus MLP, each wrapped in a residual add and a normalization.
- Final norm and a projection to the vocabulary.

Input: `idx` of shape `(B, T)`. Output: `x` of shape `(B, T, C)` after the trunk, ready for the lm head (§06).

## File map

| Path | What it is |
| - | - |
| `model.py` `LayerNorm` | LayerNorm with an optional bias. |
| `model.py` `MLP` | `c_fc` (C to 4C), GELU, `c_proj` (4C to C), dropout. |
| `model.py` `Block` | Pre-norm residual wrapper around attention and MLP. |
| `model.py` `GPTConfig` | Dataclass with the 6 model fields. |
| `model.py` `GPT.__init__` | Builds the module tree and ties the embeddings. |
| `nanochat/gpt.py` `norm` | Parameter-free RMSNorm. |
| `nanochat/gpt.py` `Linear` | `nn.Linear` that casts its weight to the input dtype. |
| `nanochat/gpt.py` `MLP` | `c_fc`, `relu(x).square()`, `c_proj`. |
| `nanochat/gpt.py` `Block` | Pre-norm residual wrapper. |
| `nanochat/gpt.py` `GPTConfig` | Dataclass with 7 model fields. |
| `nanochat/gpt.py` `GPT.__init__` | Module tree, scalars, value embeddings, rotary buffers. |

## How it works, step by step

### 1. Normalization

nanoGPT uses LayerNorm:

```python
class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
```

It exists only because PyTorch's `nn.LayerNorm` had no `bias=False` option when this was written. With `bias=False` (the default in `train.py`) there is only a scale.

nanochat uses RMSNorm with no learnable parameters at all:

```python
def norm(x):
    return F.rms_norm(x, (x.size(-1),))
```

No mean subtraction, no scale, no shift. The scale is done by the per-layer lambdas instead (§06).

### 2. The MLP

nanoGPT: `Linear(C, 4C)` → `GELU` → `Linear(4C, C)` → `Dropout`.

nanochat: `Linear(C, 4C)` → `relu(x).square()` → `Linear(4C, C)`.

`relu(x).square()` is the "relu squared" activation. It is cheap, and it keeps the values non-negative. There is no dropout in nanochat; the regularization comes from the small init and weight decay.

### 3. The block

Both are pre-norm:

```python
# nanoGPT
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))

# nanochat
x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
x = x + self.mlp(norm(x))
```

Pre-norm means the residual stream is never normalized in place. Gradients flow straight along the additions, which makes deep stacks stable. The price is that the final output must be normalized once more before the head.

nanochat's block passes extra state down: the value embedding `ve` for this layer, the rotary tables, the sliding window size, and the KV cache (§05, §12).

### 4. The module tree

nanoGPT:

```text
GPT
├── transformer (ModuleDict)
│   ├── wte: Embedding(vocab, C)
│   ├── wpe: Embedding(block_size, C)
│   ├── drop: Dropout
│   ├── h: ModuleList of n_layer Blocks
│   └── ln_f: LayerNorm
└── lm_head: Linear(C, vocab, bias=False)   # weight shared with wte
```

The sharing line is explicit:

```python
self.transformer.wte.weight = self.lm_head.weight
```

So the embedding matrix is used twice: to look up input tokens and to project to logits. This saves `vocab*C` parameters and is the GPT-2 recipe.

nanochat:

```text
GPT
├── transformer (ModuleDict)
│   ├── wte: Embedding(padded_vocab, C)
│   └── h: ModuleList of n_layer Blocks
├── lm_head: Linear(C, padded_vocab, bias=False)   # NOT tied
├── resid_lambdas: Parameter(n_layer)
├── x0_lambdas: Parameter(n_layer)
├── smear_gate: Linear(24, 1, bias=False)
├── smear_lambda: Parameter(1)
├── backout_lambda: Parameter(1)
├── value_embeds: ModuleDict layer -> Embedding(padded_vocab, kv_dim)
├── cos, sin: buffers, not persistent
```

There is no `wpe`. Position comes from rotary embeddings inside attention. The lm head is a separate matrix, and it is deliberately initialized much smaller than the embedding (0.001 versus 0.8) in `init_weights`.

### 5. The two configs

| Field | nanoGPT `GPTConfig` | nanochat `GPTConfig` |
| - | - | - |
| context | `block_size=1024` | `sequence_len=2048` |
| vocabulary | `vocab_size=50304` | `vocab_size=32768` |
| depth | `n_layer=12` | `n_layer=12` |
| heads | `n_head=12` | `n_head=6` query heads, `n_kv_head=6` KV heads |
| width | `n_embd=768` | `n_embd=768` |
| extra | `dropout=0.0`, `bias=True` | `window_pattern="SSSL"` |

### 6. Weight initialization

nanoGPT (`_init_weights`, then a second pass):

- Every `Linear`: normal with std 0.02, bias zero.
- Every `Embedding`: normal with std 0.02.
- Then every parameter whose name ends in `c_proj.weight` is re-drawn with std `0.02 / sqrt(2 * n_layer)`. This is the GPT-2 residual scaling: deeper models get smaller residual writes.

nanochat (`init_weights`, written for a model first built on the meta device):

- `wte`: normal std 0.8. `lm_head`: normal std 0.001.
- Attention `c_q`, `c_k`, `c_v`: uniform in `[-s, s]` with `s = sqrt(3) / sqrt(n_embd)`, so the standard deviation is `1/sqrt(n_embd)`. `c_proj`: zeros.
- MLP `c_fc`: uniform with 0.4x that scale. `c_proj`: zeros.
- `resid_lambdas[i] = 1.15 - 0.10*i/(L-1)`: stronger residual early, weaker late.
- `x0_lambdas[i] = 0.20 - 0.15*i/(L-1)`: more initial-embedding blend early.
- `smear_lambda = 0`, `backout_lambda = 0.2`, `smear_gate` uniform 0 to 0.02.
- Value embeddings: uniform `[-s, s]`. `ve_gate`: uniform 0 to 0.02.
- Embeddings are cast to `COMPUTE_DTYPE` (bf16 on modern GPUs) to save memory. fp16 is excluded, because the gradient scaler cannot unscale fp16 gradients.

Zero-initialized projections are a known trick: at step 0 each block is an identity plus attention, so the residual stream starts clean and the model learns to add.

### 7. The normalization math

LayerNorm, as used by nanoGPT:

```text
y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias
```

It removes the mean and rescales to unit variance, then applies a learned scale and shift. `eps=1e-5` is passed explicitly.

RMSNorm, as used by nanochat:

```text
y = x / sqrt(mean(x^2) + eps)
```

No mean subtraction, no learned scale or shift. It assumes the mean is small enough to ignore, and saves the reduction and the two parameter vectors. The function calls `F.rms_norm(x, (x.size(-1),))` with no eps, so PyTorch's default for the dtype applies. The comment in the code notes it runs in bf16 and "seems ok".

Why does dropping the mean work? The residual stream carries a large shared component, and attention and MLP weights can absorb a constant offset. Normalizing only the magnitude keeps the direction, which is what the following matmul uses. This is the argument RMSNorm's authors make, and nanochat's code simply relies on it.

nanoGPT's `LayerNorm` exists only for the `bias` switch. With `bias=False`, `F.layer_norm` gets `bias=None` and only the scale remains.

### 8. Parameter arithmetic for the GPT-2 config

The 124M name is not magic. With `n_layer=12`, `n_head=12`, `n_embd=768`, `block_size=1024`, `vocab_size=50304` and `bias=False`:

| Piece | Count |
| - | - |
| `wte` (tied with `lm_head`) | 50304 x 768 = 38,633,472 |
| `wpe` | 1024 x 768 = 786,432 |
| Per block: `c_attn` | 768 x 2304 = 1,769,472 |
| Per block: `c_proj` (attention) | 768 x 768 = 589,824 |
| Per block: MLP `c_fc` + `c_proj` | 2 x 768 x 3072 = 4,718,592 |
| Per block: two LayerNorm scales | 2 x 768 = 1,536 |
| One block total | 7,079,424 |
| 12 blocks | 84,953,088 |
| `ln_f` | 768 |
| **Total** | **124,373,760** |

So about 124.4M. Roughly two thirds of it is the blocks, and one third is the token embedding plus the position table. This is why `n_embd` and `n_layer` dominate the cost of a config change.

### 9. Why the init looks like that

The two inits follow the same logic, with different constants.

- Residual writes are small. nanoGPT re-draws every `c_proj.weight` with std `0.02 / sqrt(2 * n_layer)`. A block adds to the residual stream twice (attention and MLP), so the variance grows with `2 * n_layer`; dividing by its square root keeps the stream's scale stable as depth grows.
- Zero projections start each block as identity. In nanochat, `attn.c_proj` and `mlp.c_proj` are zeros, so `x + f(x)` is exactly `x` at step 0. The block only learns to contribute. This is the same idea as a zero-initialized residual gate.
- The embedding is large and the head is small. `wte` has std 0.8, `lm_head` 0.001. A small head means the initial logits are near zero, so the initial softmax is near uniform and the loss starts at `log(vocab)`. A large embedding gives each token a distinct, well-spread vector.
- Hidden matrices are uniform with the same std as a normal draw. `s = sqrt(3) / sqrt(n_embd)` makes `uniform(-s, s)` have std `1/sqrt(n_embd)`, the standard transformer init. Uniform is used, per the comment, to avoid outliers.
- The per-layer lambdas are a schedule, not a constant. `resid_lambdas` goes from 1.15 down to 1.05, `x0_lambdas` from 0.20 down to 0.05. Early layers keep more of the residual and blend in more of the original embedding; late layers scale down and stop looking back.

One discrepancy worth knowing: the docstring at the top of `init_weights` says `wte` has std 1.0, but the code uses 0.8. The code is what runs.

### 10. Value embeddings

`has_ve(layer_idx, n_layer)` returns `layer_idx % 2 == (n_layer - 1) % 2`. So layers alternate, and the parity is chosen so the last layer always has one.

When a layer has a value embedding, it owns an `nn.Embedding(padded_vocab, kv_dim)`. In attention, the value is `v + gate * ve`, where `gate = 3 * sigmoid(ve_gate(x[..., :12]))` per KV head. The gate input is only the first 12 channels of the hidden state, and the gate range is `(0, 3)`.

The idea (ResFormer) is that the value of a token can carry information from its identity, not only from the contextual hidden state. At the default config, one such table is 32768 x 768 = 25.2M parameters, so they are a large share of the model. §05 covers where they enter attention, and §06 covers how they are saved.

## Key data structures

| Class | Main fields |
| - | - |
| nanoGPT `GPTConfig` | `block_size`, `vocab_size`, `n_layer`, `n_head`, `n_embd`, `dropout`, `bias`. |
| nanochat `GPTConfig` | `sequence_len`, `vocab_size`, `n_layer`, `n_head`, `n_kv_head`, `n_embd`, `window_pattern`. |
| `Block` (nanoGPT) | `ln_1`, `attn`, `ln_2`, `mlp`. |
| `Block` (nanochat) | `attn`, `mlp` (norm is a function, no module). |
| `GPT` (nanochat) scalars | `resid_lambdas`, `x0_lambdas`, `smear_gate`, `smear_lambda`, `backout_lambda`. |

## Pseudocode

Simplified trunk, both repos:

```python
def trunk(idx):
    x = embed(idx)                    # + pos_embed(pos) in nanoGPT
    x = dropout(x)
    for i, block in enumerate(blocks):
        # nanochat only: rescale and blend the first embedding
        x = resid_lambda[i] * x + x0_lambda[i] * x0
        x = x + attn(norm(x))          # pre-norm
        x = x + mlp(norm(x))
    return norm(x)                   # ln_f or final rms_norm
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `n_layer`, `n_head`, `n_embd` | nanoGPT configs | Model shape. `n_embd % n_head == 0` is asserted. |
| `dropout` | nanoGPT | Dropout in MLP, attention and residual paths. 0 for pretraining. |
| `bias` | nanoGPT | Bias in Linears and LayerNorms. `False` is a bit faster and slightly better. |
| `--depth`, `--aspect-ratio`, `--head-dim` | nanochat `base_train.py` | Width = round(depth*aspect to a multiple of head_dim), heads = width/head_dim. |
| `--window-pattern` | nanochat | Per-layer long/short attention pattern (§05). |

## How it connects

- Takes token ids from the data loader (§03).
- The attention inside each block is §05.
- The `GPT` container that drives this trunk is §06.
- Its parameters are grouped for the optimizer in §07.
- The KV cache variant of the block forward is §12.

## Not confirmed

None.
