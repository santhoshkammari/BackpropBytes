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
