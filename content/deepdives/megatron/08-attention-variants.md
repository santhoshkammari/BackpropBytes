# 08. Attention variants: GQA, sliding window, MLA, DSA, CSA

> Scope: `megatron/core/transformer/multi_latent_attention.py`, `mla_layer_config.py`, `mla_qk_norm_config.py`, `experimental_attention_variant/` (`dsa.py`, `csa.py`, `deepseek_v4_hybrid_attention.py`, `absorbed_mla.py`, `dsa_kernels.py`, `dsa_layout.py`, `dsa_masking.py`, `dsa_indexer_loss.py`, `csa_utils/`), `models/gpt/experimental_attention_variant_module_specs.py`, and the window-size logic in `dot_product_attention.py` / `utils.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    A["Attention base: QKV projections + core attention"] --> G["GQA / MQA: num_query_groups < heads"]
    A --> W["Sliding window: window_size, window_attn_skip_freq"]
    A --> M["MLA: compress Q and KV into latents"]
    M --> D["DSA: indexer picks top-k keys, then sparse MLA"]
    M --> C["CSA: compress KV blocks, indexer picks top-k, plus window"]
    D --> H["DSv4 hybrid: per-layer mix of CSA and DSA"]
    C --> H
    A --> L["GDN: gated delta net, linear attention"]
    H --> P["experimental_attention_variant config"]
    L --> P
```

All variants share one base: `Attention` (section 07). Each variant changes one or two pieces:
- **How many KV heads** exist (GQA/MQA).
- **Which keys** a query may see (sliding window, DSA top-k, CSA compressed positions).
- **How K and V are stored** (MLA latents).
- **Whether attention is quadratic at all** (GDN, Mamba).

## What this part does

**Inputs:** hidden states, `PackedSeqParams`, the process groups, and a config whose `experimental_attention_variant` field selects a variant.

**Outputs:** attention output `[s, b, hidden]`, plus optional auxiliary losses (the DSA indexer loss, the MoE router loss).

Why the variants exist:
- **GQA/MQA** saves KV-cache memory in inference by sharing KV heads across query heads.
- **Sliding window** limits each token to the last `w` tokens, so cost is linear in sequence length.
- **MLA** compresses K and V into a low-rank latent, which is much smaller than a full KV cache.
- **DSA/CSA** make attention *sparse*: a learned indexer chooses which keys each query attends to. This is the DeepSeek-V3.2/V4 line of work.

## File map

| Path | What it is |
| - | - |
| `multi_latent_attention.py` (2000+ lines) | `MultiLatentAttention`, `MLASelfAttention`, `FusedMLASelfAttention`, `MLASelfAttentionSubmodules`, FLOP helpers. |
| `mla_layer_config.py` | `MLALayerConfig`: MLA settings for a layer in a hybrid stack. |
| `mla_qk_norm_config.py` | `QKNormConfigResolver`: where Q/KV norm sits for MLA vs DSA. |
| `experimental_attention_variant/dsa.py` | DeepSeek Sparse Attention: indexer, top-k, sparse core attention, KL indexer loss. |
| `experimental_attention_variant/csa.py` | Compressed Sparse Attention: `Compressor`, `CSAIndexer`, `CompressedSparseAttention`. |
| `experimental_attention_variant/deepseek_v4_hybrid_attention.py` | `DSv4HybridSelfAttention`: per-layer choice between CSA and DSA. |
| `experimental_attention_variant/absorbed_mla.py` | Absorbed-MLA decode path (weights folded into the latent space). |
| `experimental_attention_variant/dsa_kernels.py`, `dsa_layout.py`, `dsa_masking.py`, `dsa_indexer_loss.py` | Kernels, tensor layout, masks, and the indexer loss. |
| `experimental_attention_variant/csa_utils/` | Packed/sparse attention kernels and CP helpers for CSA. |
| `models/gpt/experimental_attention_variant_module_specs.py` | `get_experimental_attention_variant_module_spec()`: selects the spec by config name. |

## How it works, step by step

### 1. GQA and MQA

`num_query_groups` is the number of KV heads. With `num_query_groups == num_attention_heads` it is ordinary multi-head attention. With fewer groups, several query heads share one K/V head:

- MQA: `num_query_groups == 1`.
- GQA: `1 < num_query_groups < num_attention_heads`.

The code computes `kv_projection_size = kv_channels * num_query_groups` (`attention.py:387`). The TP split of KV heads has a special case when `num_query_groups < TP size`: each rank gets one KV head and several query heads (`attention.py:425`).

### 2. Sliding-window attention

`is_layer_window_attention(window_size, window_attn_skip_freq, layer_number)` decides if this layer uses a window. `DotProductAttention` (`dot_product_attention.py:103`) then passes `window_size` to `FusedScaleMaskSoftmax`, which masks keys farther than the window. `window_attn_skip_freq` lets every Nth layer use full attention instead, for a cheap hybrid.

### 3. MLA: multi-head latent attention

MLA (`MultiLatentAttention`, `multi_latent_attention.py:460`) does not keep full K and V per head. It keeps two low-rank latents:

| Tensor | Projection | Shape |
| - | - | - |
| Query latent | `linear_q_down_proj` | `[s, b, q_lora_rank]` |
| Query | `linear_q_up_proj` | `[s, b, heads * q_head_dim]` |
| KV latent | `linear_kv_down_proj` | `[s, b, kv_lora_rank]` |
| Key (content) | `linear_kv_up_proj` | heads × `qk_head_dim` |
| Value | `linear_kv_up_proj` | heads × `v_head_dim` |

The query head dimension is `qk_head_dim + qk_pos_emb_head_dim`: one part carries content, the other carries RoPE (`q_head_dim` at line 499). During decode, the up-projections can be "absorbed" into the attention computation, so the kernel works directly in latent space (`absorbed_mla.py`).

`MLASelfAttentionSubmodules` (line 442) lists every slot: `linear_proj`, `q_layernorm`, `kv_layernorm`, `linear_q_proj`, `linear_q_down_proj`, `linear_q_up_proj`, `linear_kv_down_proj`, `linear_kv_up_proj`, `linear_qkv_down_proj`, `core_attention`.

### 4. DSA: DeepSeek Sparse Attention

DSA adds a small **indexer** to MLA. For each query it scores every key with a cheap dot product, keeps the top-k indices, and runs the expensive MLA attention only on those keys. That turns attention from `O(s^2)` to `O(s * k)`.

The indexer must learn which keys matter. `dsa_indexer_loss.py` (and the KL function in `dsa.py`) trains it to match the true attention distribution: it computes the KL divergence between the indexer's scores and the attention scores over the selected keys. The code cites DeepSeek-V3.2, section 2.1.

Config fields (from `transformer_config.py`): `dsa_indexer_mode` (`standard` or `simplified`), `dsa_indexer_n_heads`, `dsa_indexer_head_dim`.

### 5. CSA: compressed sparse attention

CSA (`CompressedSparseAttention`, `csa.py:967`) combines three ideas:
- **Sliding window** attention, always.
- **Compression:** a `Compressor` (`csa.py:444`) builds a compressed KV representation with `compress_ratio` tokens per block (valid ratios are 0, 4, and 128).
- **Top-k retrieval:** a `CSAIndexer` (`csa.py:757`) selects which compressed positions to attend to.

The class docstring gives the exact rule:
- `ratio <= 1`: window only, no compressor and no indexer.
- `ratio > 1`: window plus compressed KV.
- `ratio == 4` and not `csa_dense_mode`: also build the indexer for learned top-k. Otherwise, attend to all causally valid compressed positions.

The compress ratio is set per layer with `--csa-compress-ratios`, for example `"[0,0,4,128,4,128]"`. Zero means no compression for that layer.

### 6. DSv4 hybrid: mixing the variants per layer

`DSv4HybridSelfAttention` (`deepseek_v4_hybrid_attention.py`) and `dsv4_hybrid_specs` build a stack where different layers use different attention: some CSA (with different ratios), some DSA. This is the `experimental_attention_variant="dsv4_hybrid"` option. The config validation at `transformer_config.py:2575` checks the combination.

### 7. GDN: linear attention

`experimental_attention_variant` also accepts `gdn` and `gdn2` (gated delta net). These are linear-attention layers from the `ssm/` family (`GatedDeltaNet`, `GatedDeltaNet2`). They use a recurrence instead of a softmax over all keys, so cost is linear in sequence length. They are chosen per layer by the hybrid layer pattern (`--hybrid-layer-pattern`, symbols `M` for Mamba, `G` for GDN, `*` for transformer).

### 8. How the variant is selected

1. `TransformerConfig.__post_init__` normalizes the name (`transformer_config.py:2355`).
2. `get_experimental_attention_variant_module_spec()` (`experimental_attention_variant_module_specs.py:137`) dispatches to the GDN, DSA or DSv4 spec.
3. `get_transformer_layer_with_experimental_attention_variant_spec()` (line 164) puts that attention into a `TransformerLayerSubmodules`.
4. `get_transformer_block_with_experimental_attention_variant_spec()` (line 286) slices the layers for this pipeline stage.

### 9. MLA in detail

Multi-head latent attention (MLA) shrinks the KV cache by caching a **latent**, not full K and V.

The dimensions (`MLATransformerConfig`):

| Name | Meaning |
| - | - |
| `qk_head_dim` | The non-positional part of each query/key head. |
| `qk_pos_emb_head_dim` | The RoPE part, added on top. `q_head_dim = qk_head_dim + qk_pos_emb_head_dim` (`multi_latent_attention.py:499`). |
| `v_head_dim` | The value head width. The query projection is `v_head_dim × num_heads` (`:497`). |
| `q_lora_rank` | If set, queries go down to this rank and up again; if `None`, one direct projection. |
| `kv_lora_rank` | The KV latent width, plus RoPE. |

The forward path in `MLASelfAttention.__init__` (`:966`):

1. **Query:** `linear_q_down_proj` (`hidden → q_lora_rank`), a norm, then `linear_q_up_proj` (`q_lora_rank → heads × q_head_dim`). Without a LoRA rank, a single `linear_q_proj`.
2. **KV:** `linear_kv_down_proj` (`hidden → kv_lora_rank`), `kv_layernorm`, then `linear_kv_up_proj` to key and value. The RoPE part is carried separately.
3. **Cache:** only the latent (plus the RoPE key) is stored per token. At decode time the up-projection can be folded into the attention math ("absorbed MLA"), which avoids materializing full K and V. `resolve_absorbed_mla_decode_kernel()` (`:309`) picks the kernel; `FusedMLASelfAttention` (`:1934`) adds fused Q-up-projection + RoPE + MXFP8 quantization kernels.

`MLASelfAttentionSubmodules` (`:442`) names every slot, so a model can choose fused or plain linears, and QK-norm or no norm, without changing the layer.

### 10. DSA: sparse attention with a learned indexer

DeepSeek Sparse Attention (DSA) keeps full attention only over the `k` keys that an **indexer** scores highest.

- `DSAIndexer` (`dsa.py:2233`) is a small attention-like module. It projects queries and keys to a small index dimension, applies RoPE (`rotate_activation`, `:337`), and computes a score per key (`_compute_index_scores`, `:794`).
- `DSAttention` (`:2892`) takes `index_topk` (`dsa_indexer_topk`), the top-k `k`, and runs the main MLA attention only on those positions (`_run_sparse_attention`, `:199`).
- **Index sharing:** with `dsa_indexer_topk_freq > 1`, one layer computes the indices and later layers reuse them (`index_share`, `source_dsa_compute_layer()`, `:134`). `is_dsa_skip_topk_layer()` (`:121`) says which layer skips.
- **Indexer training:** the indexer is a model, so it needs a loss. `compute_dsa_indexer_loss()` (`:582`) compares the indexer's distribution with the attention distribution as a teacher (`_compute_indexer_teacher_probabilities`, `:720`), and `FusedDSAIndexerLoss` (`:1768`) runs the fused forward and backward. `DSAIndexerLossLoggingHelper` (`:356`) reports it.
- **Kernels:** `fused_qk_topk_naive()` (`:860`), `fused_qk_topk_kpool()` (`:1219`) and `fused_qk_topk_chunked()` (`:1422`) compute scores and top-k in one pass. "kpool" compresses keys into pools first (`_kpool_compress_keys`, `:920`), so long sequences stay cheap.

The saving is quadratic: cost becomes `O(s·k)` instead of `O(s²)` for the sparse part, plus the indexer's smaller cost.

### 11. CSA: compressed sparse attention

Compressed Sparse Attention (`csa.py:967`) combines two ideas:

1. **Sliding window:** each query always sees the last `csa_window_size` tokens (`get_window_topk_idxs`, `:78`).
2. **Compression:** the `Compressor` (`:444`) pools blocks of keys and values into fewer compressed entries (`ratio` tokens per entry), so a query can attend to a long past cheaply.

The `compress_ratio` decides what is built:

| `compress_ratio` | What runs |
| - | - |
| `<= 1` | Window only; no compressor, no indexer. |
| `> 1` | Window plus compressed KV from the `Compressor`. |
| `== 4` and not `csa_dense_mode` | Also `CSAIndexer` (`:757`): learned top-k over the compressed positions. |
| otherwise | All causally valid compressed positions are attended (dense over the compressed set). |

Two implementation facts: the native SBHD slice supports only TP size 1 (`:1012`), and each head has a learnable attention sink, `attn_sink` (`:1031`), kept in fp32.

### 12. DSv4 hybrid and GDN

- **DSv4 hybrid:** `deepseek_v4_hybrid_attention.py` builds a stack where different layers use CSA or DSA, with `dsv4_layer_config.py` holding the per-layer settings and `deepseek_v4_hybrid_attention_module_specs.py` producing the specs. This is the heterogeneous-layer pattern from §07 applied to attention.
- **GDN (gated delta net):** a linear attention variant in `core/ssm/gated_delta_net/`. Instead of a growing KV cache it keeps a fixed recurrent state, updated with a delta rule and a gate. Cost is linear in sequence length, so it is used in hybrid stacks next to full attention layers. `gdn_kernel_backend.py` picks the kernel; `kda_layer_config.py` configures the related KDA variant.

### 13. Choosing the backend and the mask

Two different choices are often confused:

- **Which attention variant** (GQA, MLA, DSA, CSA, GDN) is chosen by the model config: `num_query_groups`, `experimental_attention_variant`, and the layer specs. This decides the math.
- **Which kernel backend** runs that math is `AttnBackend` (`enums.py`): `flash`, `fused` (the fused softmax kernel), `unfused` (plain torch), `local`, or `auto`. `DotProductAttention` (`dot_product_attention.py:29`) reads it and dispatches. `auto` picks by shape, dtype and mask.

The mask type is `AttnMaskType` (`enums.py`): `padding`, `causal`, `no_mask`, `padding_causal` (THD), `arbitrary`, `causal_bottom_right`. Sliding-window masks are built by `is_layer_window_attention()` and `window_size`; `window_attn_skip_freq` lets every n-th layer use full attention instead of a window.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `MLASelfAttentionSubmodules` | `multi_latent_attention.py:442` | `linear_proj`, `q_layernorm`, `kv_layernorm`, `linear_q_proj`, `linear_q_down_proj`, `linear_q_up_proj`, `linear_kv_down_proj`, `linear_kv_up_proj`, `linear_qkv_down_proj`, `core_attention`. |
| `MultiLatentAttention` | `multi_latent_attention.py:460` | `query_projection_size`, `q_head_dim`, `key_hidden_size`, `val_hidden_size`, `softmax_scale`, `recompute_up_proj`. |
| `MLASelfAttention` | `multi_latent_attention.py:966` | The concrete Q/KV latents and their linears. |
| `CompressedSparseAttention` | `csa.py:967` | `compress_ratio`, `window_size`, `v_head_dim`, `num_attention_heads`, `softmax_scale`, `use_fused_kernels`, attention sink. |
| `Compressor` | `csa.py:444` | Compressed KV builder (`linear_wkv`, `linear_wgate`, `norm`). |
| `CSAIndexer` | `csa.py:757` | Learned top-k selector over compressed positions. |

## Pseudocode

Simplified DSA core:

```python
# MLASelfAttention with a DSA indexer (simplified)
q_latent = q_down(x)                    # [s, b, q_lora_rank]
q = q_up(q_latent)                      # [s, b, heads, qk_head_dim + rope_dim]
kv_latent = kv_down(x)                  # [s, b, kv_lora_rank]
k, v = kv_up(kv_latent)                 # content key + value

q, k = apply_rope(q, k)                 # only the rope part

# indexer: cheap scores and top-k
idx_scores = indexer(q, k)              # [b, s_q, s_k]
topk = idx_scores.topk(index_topk, dim=-1).indices

# sparse MLA attention on the selected keys only
out = sparse_mla(q, k, v, topk)         # FlashMLA-style kernel

# train the indexer to match the true attention distribution
true_scores = full_attention_scores(q, k)          # detached
index_loss = kl_div(log_softmax(idx_scores[topk]), softmax(true_scores[topk]))
loss += index_loss * loss_coeff
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--num-query-groups` | `TransformerConfig.num_query_groups` | Number of KV heads (GQA/MQA). |
| `--window-size`, `--window-attn-skip-freq` | `TransformerConfig.window_size`, `window_attn_skip_freq` | Sliding window. |
| `--multi-latent-attention` | `TransformerConfig.multi_latent_attention` | Use MLA layers. |
| `--q-lora-rank`, `--kv-lora-rank` | `MLATransformerConfig.q_lora_rank`, `kv_lora_rank` | Latent sizes. |
| `--qk-head-dim`, `--qk-pos-emb-head-dim`, `--v-head-dim` | `MLATransformerConfig` | MLA head shapes. |
| `--output-projection-groups`, `--output-projection-lora-rank` | `MLATransformerConfig` | Grouped low-rank output projection. |
| `--cache-mla-latents`, `--mla-down-proj-fusion` | `MLATransformerConfig` | Latent caching and fused down-projection. |
| `--csa-compress-ratios` | `TransformerConfig` (via `_add_experimental_attention_variant_args`) | Per-layer CSA ratios (0, 4, 128). |
| `--linear-attention-freq`, `--hybrid-layer-pattern` | `TransformerConfig` | Mix of linear-attention layers and transformer layers. |
| `--experimental-attention-variant` | `TransformerConfig.experimental_attention_variant` | `gdn`, `gdn2`, `dsa`, `dsv4_hybrid`. |

## How it connects

- **Gets from §07:** the `Attention` base, QKV layout, RoPE utilities and `core_attention` slot.
- **Gets from §06:** `PackedSeqParams`, CP groups and layout views. DSA/CSA support packed THD input.
- **Gets from §03:** column/row parallel linears for the latent projections.
- **Gives to §09:** the sparse indexer and the MoE router can share the same auxiliary-loss machinery.
- **Gives to §14:** MLA latents and sparse selection change the KV cache of inference.

## Not confirmed

- I did not run any of these variants. Their behavior is read from the class docstrings, the config validation and the dispatch code.
- The exact kernel used for sparse MLA depends on installed packages (`flash_mla`, TE version, `fast_hadamard_transform`). The code has fallbacks; I did not trace all of them.
- I did not verify how `dsv4_hybrid` maps each layer number to CSA or DSA; the specs module builds it from per-layer configs.
