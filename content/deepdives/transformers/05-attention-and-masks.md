# 05. Attention: the interface, the backends and the masks

> Scope: `src/transformers/masking_utils.py`, `src/transformers/modeling_attn_mask_utils.py`, `src/transformers/modeling_flash_attention_utils.py`, `src/transformers/modeling_rope_utils.py`, `src/transformers/utils/attention_visualizer.py`, `src/transformers/integrations/{sdpa_attention,flash_attention,flex_attention,eager_paged,flash_paged,sdpa_paged}.py`, the `AttentionInterface` part of `src/transformers/modeling_utils.py`, the attention parts of `src/transformers/configuration_utils.py` and `src/transformers/models/qwen3/modeling_qwen3.py`, and `docs/source/en/attention_interface.md`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    A["Qwen3Model.forward"] --> B["create_causal_mask (masking_utils.py)"]
    B --> C["_preprocess_mask_arguments"]
    C --> D["AttentionMaskInterface lookup"]
    D --> E["sdpa_mask / eager_mask / flash_attention_mask / flex_attention_mask"]
    E --> F["mask_function: causal, padding, overlays"]
    F --> G["4D bool, 4D float, 2D mask or BlockMask"]
    A --> H["Qwen3Attention.forward"]
    H --> I["AttentionInterface.get_interface"]
    I --> J["eager / sdpa / flash_attention_2 / flex / paged"]
    J --> K["attn_output (batch, seq, heads, head_dim)"]
    G --> H
```

This section explains how a model asks for attention without knowing which kernel runs it.
You will understand the function contract that every backend obeys, and the registry that maps a
name such as `sdpa` or `flash_attention_2` to a function.
You will see how the reference `eager` backend computes the scores, step by step, with shapes.
You will see why Flash Attention needs a different input form, and how the padding mask becomes
`cu_seqlens`.
Finally, you will see how the mask is built once, in the form each backend expects, and how RoPE
parameters are computed and applied.

## What this part does

Attention is the only place where every token meets every other token. A transformer layer
projects hidden states into queries, keys and values, then mixes the values by how much each query
matches each key. The math is the same in every implementation. What changes is the path: a plain
PyTorch matmul and softmax (`eager`), a fused PyTorch primitive (`sdpa`), a tiled CUDA kernel
(`flash_attention_2`), a compiler-generated kernel (`flex_attention`), or a paged kernel for
continuous batching (`paged|eager`).

This subsystem exists to keep that choice out of the model code. The model file only does this:

1. Project to `query_states`, `key_states`, `value_states`.
2. Apply RoPE.
3. Update the cache.
4. Call `ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)`.
5. Reshape the result and apply `o_proj`.

Everything else is dispatch. The input is a set of tensors plus a 2D padding mask from the
tokenizer. The output is an attention tensor with the same sequence layout as the query, and
optionally the attention weights.

The second half of the subsystem builds masks. A causal model cannot let token `i` read token
`j > i`, a padded batch cannot let any token read padding, and a sliding-window model adds another
bound. `masking_utils.py` turns these rules into the tensor form each backend needs: a 4D boolean
tensor for SDPA, a 4D float tensor for eager, a 2D padding mask for Flash Attention, or a
`BlockMask` for Flex Attention.

Real entry points:

- `transformers.masking_utils.create_causal_mask` and friends, called from `Qwen3Model.forward`.
- `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS`, used by each `*Attention` module.
- `transformers.masking_utils.ALL_MASK_ATTENTION_FUNCTIONS`, used inside the `create_*_mask` functions.
- `transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS`, used by each model's `RotaryEmbedding`.

## File map

| path | what it does |
|---|---|
| `src/transformers/masking_utils.py` | Mask functions and combinators. Mask builders per backend (`sdpa_mask`, `eager_mask`, `flash_attention_mask`, `flex_attention_mask`). The `AttentionMaskInterface` registry. `create_causal_mask`, `create_bidirectional_mask`, `create_sliding_window_causal_mask`, `create_chunked_causal_mask`, `create_masks_for_generate`, and the per-layer dispatch table. |
| `src/transformers/modeling_attn_mask_utils.py` | Deprecated legacy `AttentionMaskConverter` and the old `_prepare_4d_*` helpers. Kept for backward compatibility. |
| `src/transformers/modeling_flash_attention_utils.py` | The Flash Attention plumbing: lazy imports of FA2/FA3/FA4 or Hub kernels, `_upad_input`, `_get_unpad_data`, `prepare_fa_kwargs_from_position_ids`, `_process_flash_attention_kwargs`, `_flash_attention_forward`, `FlashAttentionKwargs`, and the compatibility matrices. |
| `src/transformers/modeling_rope_utils.py` | RoPE parameter computation: `ROPE_INIT_FUNCTIONS`, the `dynamic_rope_update` decorator, `RopeParameters`, and `RotaryEmbeddingConfigMixin` (standardization and validation). |
| `src/transformers/utils/attention_visualizer.py` | `AttentionMaskVisualizer` and `generate_attention_matrix_from_mask`: print an attention matrix as a terminal grid for a given model and sentence. |
| `src/transformers/modeling_utils.py` | `AttentionInterface` and the global `ALL_ATTENTION_FUNCTIONS`. Also the dispatch and validation code `_check_and_adjust_attn_implementation`, `get_correct_attn_implementation`, `set_attn_implementation`. |
| `src/transformers/integrations/sdpa_attention.py` | `sdpa_attention_forward`, plus `repeat_kv`, `pack_gqa`, `use_gqa_in_sdpa`, `create_position_bias_mask`. |
| `src/transformers/integrations/flash_attention.py` | `flash_attention_forward`: transpose to FA layout, pad value head dim if needed, call `_flash_attention_forward`. |
| `src/transformers/integrations/flex_attention.py` | `flex_attention_forward`, `make_flex_block_causal_mask`, `compile_friendly_flex_attention`, and LSE helpers. |
| `src/transformers/integrations/eager_paged.py` | `eager_paged_attention_forward`, the only `paged` function still registered. |
| `src/transformers/integrations/flash_paged.py` | `paged_attention_forward`, deprecated in favor of `flash_attention_forward`. |
| `src/transformers/integrations/sdpa_paged.py` | `sdpa_attention_paged_forward`, deprecated in favor of `sdpa_attention_forward`. |
| `src/transformers/configuration_utils.py` | The `_attn_implementation` property and setter (recursive over sub-configs), the `output_attentions` setter, and the RoPE mixin usage. |
| `src/transformers/models/qwen3/modeling_qwen3.py` | A concrete model family: `Qwen3Attention`, its local `eager_attention_forward`, `repeat_kv`, `apply_rotary_pos_emb`, `Qwen3RotaryEmbedding`, and the `create_causal_mask` calls in `Qwen3Model.forward`. |
| `src/transformers/cache_utils.py` | `Cache.get_mask_sizes` and `Cache.get_query_offset`, which tell the mask code the key/value length and offsets. |
| `docs/source/en/attention_interface.md` | User-facing documentation of the backends, the custom registration workflow, and the mask conventions. |

## How it works, step by step

### 1. The attention function contract

Every backend is a callable with the same first five positional arguments:

```python
def attention_fn(module, query, key, value, attention_mask, **kwargs):
    ...
    return attn_output, attn_weights_or_none
```

- `module` is the calling `*Attention` layer. The function reads attributes such as
  `module.num_key_value_groups`, `module.is_causal`, `module.training` and `module.layer_idx`.
- `query` has shape `(batch, num_heads, q_len, head_dim)`.
- `key` and `value` have shape `(batch, num_key_value_heads, kv_len, head_dim)`.
- `attention_mask` is whatever the mask subsystem produced for this backend. It can be `None`.
- `kwargs` carries optional arguments. The common ones are `dropout`, `scaling`, `is_causal`,
  `sliding_window`, `softcap`, `s_aux`, `position_bias`, `output_attentions`, and the
  `FlashAttentionKwargs` fields.
- The return is a tuple `(attn_output, attn_weights)`. `attn_output` has shape
  `(batch, q_len, num_heads, head_dim)` in the Qwen3 eager path. `attn_weights` is `None` for
  `sdpa` and Flash Attention. Eager returns the real weights. Flex Attention returns the log-sum-exp
  as the second element.

The docs in `docs/source/en/attention_interface.md` state the same rule: custom functions must keep
the required arguments and return format, and must accept `**kwargs` because models pass extra
arguments.

A concrete call site is `Qwen3Attention.forward` in `models/qwen3/modeling_qwen3.py`:

```python
attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
    self.config._attn_implementation, eager_attention_forward
)
attn_output, attn_weights = attention_interface(
    self, query_states, key_states, value_states, attention_mask,
    dropout=0.0 if not self.training else self.attention_dropout,
    scaling=self.scaling,
    sliding_window=self.sliding_window,
    **kwargs,
)
```

`scaling` is `head_dim ** -0.5`, set in `Qwen3Attention.__init__`. `sliding_window` is `None`
except on sliding layers.

### 2. The registry: `AttentionInterface` and `ALL_ATTENTION_FUNCTIONS`

`AttentionInterface` is defined in `modeling_utils.py`. It extends `GeneralInterface` from
`utils/generic.py`, a `MutableMapping` with two layers: a class-wide `_global_mapping` and a
per-instance `_local_mapping`. `__getitem__` checks the local mapping first. `register` is a
classmethod that updates the global mapping, so a registration is visible from every instance.

The global mapping at this commit is:

| name | function | defined in |
|---|---|---|
| `flash_attention_4` | `flash_attention_forward` | `integrations/flash_attention.py` |
| `flash_attention_3` | `flash_attention_forward` | `integrations/flash_attention.py` |
| `flash_attention_2` | `flash_attention_forward` | `integrations/flash_attention.py` |
| `flex_attention` | `flex_attention_forward` | `integrations/flex_attention.py` |
| `sdpa` | `sdpa_attention_forward` | `integrations/sdpa_attention.py` |
| `paged|eager` | `eager_paged_attention_forward` | `integrations/eager_paged.py` |

Note what is not in the table: `eager`. There is no global eager function because each model
defines its own `eager_attention_forward` (for example `models/qwen3/modeling_qwen3.py`). The model
passes it as the `default` argument of `get_interface`. `get_interface` accepts the name `eager`
without a lookup, warns when the name is `None`, strips a redundant `paged|` prefix with a
warning, and raises `KeyError` for any other unknown name.

`ALL_ATTENTION_FUNCTIONS` is the global instance every model imports. A model that wants a local
override creates its own `AttentionInterface()` instance and registers into it. `register` still
updates the shared global mapping, which is the reason for the class-level design.

### 3. `eager_attention_forward`: the reference implementation

The Qwen3 version is in `models/qwen3/modeling_qwen3.py`. It is the clearest way to see the math.
Let `B` be batch, `Hq` query heads, `Hkv` key/value heads, `Tq` query length, `Tk` key/value length,
`D` head dim.

Step by step:

1. `repeat_kv(key, module.num_key_value_groups)` with `n_rep = Hq // Hkv`.
   `(B, Hkv, Tk, D)` becomes `(B, Hkv, n_rep, Tk, D)` by `expand`, then reshape to
   `(B, Hkv * n_rep, Tk, D) = (B, Hq, Tk, D)`. `repeat_kv` returns early when `n_rep == 1`.
   This one function covers MHA (`Hkv == Hq`, no-op), GQA (`1 < Hkv < Hq`) and MQA (`Hkv == 1`).
2. `attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling`.
   `(B, Hq, Tq, D) @ (B, Hq, D, Tk)` gives `(B, Hq, Tq, Tk)`.
3. If `attention_mask is not None`, add it: `attn_weights = attn_weights + attention_mask`.
   The eager mask is a float tensor with `0` at allowed positions and the dtype minimum at blocked
   positions. Addition is the masking operation.
4. `softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)`. The softmax is computed in
   float32 for stability, then cast back.
5. Dropout: `nn.functional.dropout(attn_weights, p=dropout, training=module.training)`.
6. `attn_output = torch.matmul(attn_weights, value_states)`.
   `(B, Hq, Tq, Tk) @ (B, Hq, Tk, D)` gives `(B, Hq, Tq, D)`.
7. `attn_output.transpose(1, 2).contiguous()` gives `(B, Tq, Hq, D)`. The layer then reshapes to
   `(B, Tq, Hq * D)` and applies `o_proj`.

The eager path always materializes the `Tq x Tk` score matrix. That is why it is slow and memory
heavy for long sequences, and why it is the reference rather than the default.

### 4. `sdpa_attention_forward`: dispatch to PyTorch kernels

`integrations/sdpa_attention.py` wraps `torch.nn.functional.scaled_dot_product_attention`. That
PyTorch function chooses among a math kernel, a memory-efficient kernel, a Flash Attention kernel
and (on some devices) cuDNN. Transformers passes the tensors and the policy flags, and PyTorch
picks the kernel.

The mask is passed as `attn_mask`. SDPA accepts a boolean mask (True means keep) or an additive
float mask. The 4D mask from `sdpa_mask` is boolean, shape `(B, 1, Tq, Tk)`, and broadcasts over
heads.

Key details in the code:

- GQA handling is a three-way choice in `sdpa_attention_forward`:
  - If `use_gqa_in_sdpa` returns True, set `enable_gqa=True` and let SDPA broadcast the key/value
    heads. That helper returns True when `TRANSFORMERS_SDPA_FORCE_GQA=1`, on XPU with
    torch >= 2.8, on MPS with torch >= 2.13, and on CUDA/NPU only when there is no mask and
    `head_dim <= 256`.
  - Else, if `q_length == 1` and we are not compiling, `pack_gqa` reshapes the query from
    `(B, Hq, 1, D)` to `(B, Hkv, n_rep, D)`, and the mask and position bias the same way. This
    avoids expanding key/value during decoding.
  - Else, `repeat_kv` expands key and value.
- `is_causal` is `q_length > 1 and attention_mask is None and is_causal`, where `is_causal`
  defaults to `module.is_causal`. SDPA's causal mask is upper-left aligned. With a cache,
  `kv_len > q_len`, so a plain `is_causal=True` would be wrong for prefill. That is why the mask
  must be passed whenever `kv_len != q_len`.
- If `is_causal` is True, the mask is `None`, `q_len > 1` and `kv_len > q_len`, the code slices key
  and value to `q_len`. This lets SDPA take the Flash kernel, which requires equal lengths.
- `softcap` raises `ValueError`. `output_attentions=True` only logs a warning, because SDPA cannot
  return the weights.
- If `position_bias` is given (for example ALiBi-style or relative position bias), it is merged
  into a float mask by `create_position_bias_mask`, and `is_causal` is set to False.
- The return is `(attn_output, None)`.

The output is reshaped to `(B, Hkv * n_rep, Tq, D)` then transposed to `(B, Tq, ...)`, which undoes
`pack_gqa`.

### 5. Flash Attention 2, 3 and 4: the varlen path

Flash Attention does not accept a 4D attention mask. Its kernel tiles the computation and never
materializes the score matrix, so an arbitrary element-wise bias would break the tiling. It accepts
only a few controls: a causal flag, a window size, softcap, and for the varlen kernel the
cumulative sequence lengths `cu_seqlens_q`, `cu_seqlens_k` and the maximum lengths
`max_length_q`, `max_length_k`.

The entry is `flash_attention_forward` in `integrations/flash_attention.py`. It transposes from
`(B, H, T, D)` to `(B, T, H, D)`, because FA uses the non-transposed layout. It pads the value head
dim to the query head dim when the kernel needs equal dims (`_flash_need_head_padding`, which
consults the implementation name, the GPU compute capability and the head dims). It then calls
`_flash_attention_forward` in `modeling_flash_attention_utils.py`.

`_flash_attention_forward` selects one of four paths:

```mermaid
flowchart TD
    A["_flash_attention_forward"] --> B["lazy_import_flash_attention"]
    B --> C{"block_table, k_cache, v_cache given?"}
    C -->|yes| D["flash_attn_with_kvcache (paged)"]
    C -->|no| E{"attention_mask is not None?"}
    E -->|yes| F["_upad_input"]
    F --> G["flash_attn_varlen_func"]
    G --> H["pad_fn back to batch shape"]
    E -->|no| I{"cu_seq_lens and max_length given?"}
    I -->|yes| J["flatten and flash_attn_varlen_func"]
    I -->|no| K{"_is_packed_sequence(position_ids)?"}
    K -->|yes| L["prepare_fa_kwargs_from_position_ids"]
    L --> M["flash_attn_varlen_func"]
    K -->|no| N["flash_attn_func (dense, same length)"]
```

1. Paged path: when `block_table`, `cu_seq_lens_k`, `k_cache` and `v_cache` are all present,
   `flash_attn_with_kvcache` reads and writes the paged cache. `cache_seqlens` is derived from
   `cu_seq_lens_k`. This path is decode-only in the current code. The function is wrapped with
   `torch.compiler.disable`, because paged FA does not compile. The cache itself is the topic of
   §11, and continuous batching is §10.
2. Padded path: if `attention_mask` is not None, `_upad_input` removes padding.
3. Pre-computed varlen path: if `cu_seq_lens_q`, `cu_seq_lens_k`, `max_length_q` and `max_length_k`
   were passed (they are the `FlashAttentionKwargs` fields), the tensors are flattened and passed
   to `flash_attn_varlen_func`.
4. Position-id path: if `_is_packed_sequence(position_ids, batch_size)` is true (batch size 1,
   more than one position, and the positions are not a single increasing run), the code calls
   `_prepare_from_posids`, which flattens q/k/v and calls `prepare_fa_kwargs_from_position_ids`.
5. Dense path: otherwise all sequences have the same length, and `flash_attn_func` runs on the
   padded batch.

`_upad_input` is the heart of the padded path. `_get_unpad_data(attention_mask)` computes:

```python
seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
max_seqlen_in_batch = seqlens_in_batch.max().item()
cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
```

So `cu_seqlens` is `[0, len0, len0+len1, ...]`, the offsets of each sequence in the flattened
token axis. `indices` selects the non-padding tokens. Key and value are gathered with
`_index_first_axis`. Query handling depends on the case: if `q_len == kv_len` it reuses the key
indices; if `q_len == 1` (decode) it uses one query per sequence; if the attention is non-causal
(cross-attention) it keeps every query; otherwise it slices the mask to the last `q_len` positions
and unpads the query separately.

`prepare_fa_kwargs_from_position_ids` is the function that derives varlen metadata from position
ids. Each packed sequence restarts at the minimum position id, so
`indices_q = (position_ids.reshape(-1) == position_ids.min()).nonzero()`. Then
`cu_seq_lens_q = cat(indices_q, [numel])`, `cu_seq_lens_k = cu_seq_lens_q`, and
`max_length_q = max_length_k = cu_seq_lens_q.diff().max()`. One may look for an older function
named `prepare_fa2_from_position_ids`; that name does not exist at this commit (see "Not confirmed").

`_process_flash_attention_kwargs` translates the Hugging Face arguments to the kernel's own names:
`dropout` to `dropout_p`, `sliding_window` to `window_size` (as an inclusive
`(sliding_window - 1, sliding_window - 1)` pair for causal), `block_table` to `page_table` when
needed, `s_aux` to `learnable_sink` when needed, plus `softcap`, `cache_seqlens` and `deterministic`
(from `FLASH_ATTENTION_DETERMINISTIC`). Which arguments a given kernel supports is inspected once
with `inspect.signature` in `_lazy_define_process_function`, because `torch.compile` needs a
static set.

`lazy_import_flash_attention` loads the implementation on first use and caches it in module
globals. The fallback tables are `FLASH_ATTN_KERNEL_FALLBACK` (for example `flash_attention_2` to
`kernels-community/flash-attn2`), `FLASH_ATTN_KERNEL_DEVICES`, and
`FLASH_ATTENTION_COMPATIBILITY_MATRIX` with entries for FA 2, 3 and 4 (device support and minimum
CUDA compute capability, for example Ampere for FA3 and Hopper for FA4).

Why the 4D mask cannot work: the kernel needs to know sequence boundaries, not element-wise
allowed positions, to skip whole tiles. A 2D mask gives exactly that after unpadding, because each
row is one sequence. Arbitrary patterns cannot be expressed this way. `masking_utils.py` guards
this with `_raise_if_flash_attention_drops_overlays`: if Flash Attention is requested together
with `or_mask_function`, `and_mask_function` or `block_sequence_ids`, it raises instead of silently
ignoring the pattern. Chunked attention also raises when the key/value length exceeds the chunk
size, because FA cannot respect the chunk pattern.

### 6. The mask machinery: functions, combinators, overlays

`masking_utils.py` is built on one primitive:

```python
def mask_function(batch_idx, head_idx, q_idx, kv_idx) -> bool
```

It takes four indices and returns True when the query at `q_idx` may attend to the key at
`kv_idx`. This is the same `mask_mod` shape that PyTorch Flex Attention uses.

The base functions:

| function | rule | meaning |
|---|---|---|
| `causal_mask_function` | `kv_idx <= q_idx` | lower triangular |
| `bidirectional_mask_function` | `q_idx >= 0` | everything allowed, kept index-based for non-vmap expansion |
| `sliding_window_overlay(s)` | `kv_idx > q_idx - s` | at most `s` tokens back, used with causal |
| `sliding_window_bidirectional_overlay(s)` | `abs(q_idx - kv_idx) <= s` | window on both sides |
| `chunked_overlay(size, left_padding)` | same chunk index | block-diagonal chunks |
| `blockwise_overlay(block_sequence_ids)` | same group and group >= 0 | bidirectional inside an image block, causal between blocks |
| `padding_mask_function(padding_mask)` | `padding_mask[b, kv_idx]` | drop padding keys |
| `packed_sequence_mask_function(packed)` | same sequence id | isolate packed sequences |
| `restrict_negative_kv_positions(fn)` | `kv_idx >= 0 and fn(...)` | drop unwritten circular-buffer slots |

Combinators compose them: `and_masks(*fns)` intersects, `or_masks(*fns)` unions. For example
`sliding_window_causal_mask_function(s)` is
`and_masks(sliding_window_overlay(s), causal_mask_function)`. `remap_positions_for_packed_sequence`
feeds per-sequence indices to the next function instead of absolute indices.
`add_offsets_to_mask_function` shifts indices by the query and key offsets.

The mask functions are written with tensor operations (`kv_idx <= q_idx`), so they work on scalar
indices and on broadcast tensors. Two expansion strategies turn them into a full 4D mask:

- `_non_vmap_expansion_sdpa` reshapes the index vectors to `(B,1,1,1)`, `(1,1,1,1)`, `(1,1,Tq,1)` and
  `(1,1,1,Tk)`. Broadcasting evaluates the function on the whole grid at once. The head axis has
  size 1 because `head_arange = torch.arange(1)`: the mask is shared by all heads.
- `_vmap_expansion_sdpa` applies `torch.vmap` over the four axes. It is used when the user supplies a
  custom `or_mask_function` or `and_mask_function`, because those are not guaranteed to be
  index-based. `TransformGetItemToIndex` wraps the call because vmap cannot handle `.item()` inside
  indexing.

### 7. Building the 4D mask: `sdpa_mask` and `eager_mask`

`sdpa_mask` is the central builder. Its signature is
`sdpa_mask(batch_size, q_length, kv_length, q_offset=0, kv_offset=0, mask_function=causal_mask_function, attention_mask=None, local_size=None, allow_is_causal_skip=True, allow_is_bidirectional_skip=False, use_vmap=False, device="cpu", **kwargs)`.

It returns a 4D boolean tensor `(batch_size, 1, q_length, kv_length)`, where True means attend.
The steps:

1. `prepare_padding_mask(attention_mask, kv_length, kv_offset)` pads the 2D mask on the right if
   the key length is longer than the mask.
2. Skip if possible. `_ignore_causal_mask_sdpa` returns True when SDPA's own `is_causal` gives the
   same result: `q_length == 1` or `kv_length == q_length`, no real padding, and not tracing or
   exporting. `_ignore_bidirectional_mask_sdpa` does the same for full attention. Then the
   function returns `None`, and the backend uses `is_causal` instead.
3. If a padding mask exists, `mask_function = and_masks(mask_function, padding_mask_function(padding_mask))`.
4. Build index ranges, with the offsets added: `q_arange = arange(q_length) + q_offset`,
   `kv_arange = arange(kv_length) + kv_offset`. If `kv_offset` is a tensor (static sliding-window
   cache), the function is wrapped in `restrict_negative_kv_positions`.
5. Evaluate the function over the grid with one of the two expansion methods.
6. Expand to `(batch_size, -1, q_length, kv_length)`.

`eager_mask` calls `sdpa_mask` with `allow_is_causal_skip=False`, then converts:

```python
mask = torch.where(mask, torch.zeros((), dtype=dtype), torch.finfo(dtype).min)
```

So True becomes `0.0` and False becomes the dtype minimum, which is the additive convention the
eager function expects. `eager_mask` can still return `None` for a fully bidirectional, unpadded mask when `allow_is_bidirectional_skip=True`.

`flash_attention_mask` does almost nothing. It slices the 2D mask to the last `kv_length`
positions, expands it over the batch if `kv_offset` is a tensor, and returns `None` when the mask
covers `kv_length` positions and is all ones. Flash Attention then gets either `None` (dense causal
path) or a 2D mask used only to compute `cu_seqlens`.

`flex_attention_mask` builds the same `mask_function` (with padding and offsets), then calls
`create_block_mask(mask_mod=..., B=batch_size, H=None, Q_LEN=q_length, KV_LEN=kv_length)`. The
result is a `BlockMask`, a compressed representation that Flex Attention uses to skip empty blocks.
It is compiled with `torch.compile` unless we are already compiling.

### 8. `create_causal_mask`: what a model calls in `forward`

`Qwen3Model.forward` does not build a mask by hand. It builds a keyword dict and calls
`create_causal_mask(**mask_kwargs)` (and `create_sliding_window_causal_mask` if the model has
sliding layers). The kwargs are `config`, `inputs_embeds`, `attention_mask`, `cache`, `position_ids`.

`create_causal_mask` does the following:

1. If `config.is_causal` is False, it delegates to `create_bidirectional_mask`. This is how a
   decoder-only model runs as an encoder.
2. It picks a layer index. With a hybrid cache (sliding plus full layers), it uses
   `find_first_full_attention_index(cache)` unless the caller passed `layer_idx`.
3. `_preprocess_mask_arguments` returns `(early_exit, attention_mask, packed_sequence_mask, q_length, kv_length, q_offset, kv_offset)`.
   It returns early if the input mask is already 4D, if the cache is a `PagedAttentionCache`, or if
   the implementation has no registered mask builder (for example `paged|eager`). Otherwise it reads
   sizes from the cache: `cache.get_query_offset(layer_idx)` and
   `cache.get_mask_sizes(q_length, layer_idx)`. Without a cache, `kv_length` is the query length or
   the encoder length, and the offsets are 0.
4. It detects packed sequences with `find_packed_sequence_indices(position_ids)` when there is no
   2D mask and no cache. The function takes the diff of position ids and a cumulative sum, so a
   jump larger than 1 starts a new sequence. It returns `None` when there is only one sequence.
5. It composes the overlays in a strict order: `or_mask_function`, then `and_mask_function`, then
   packed-sequence remapping, then `blockwise_overlay`, then `packed_sequence_mask_function`. The
   code comments warn that the order matters for correctness.
6. It looks up `mask_interface = ALL_MASK_ATTENTION_FUNCTIONS[config._attn_implementation]` and
   calls it with the offsets, lengths, `allow_is_causal_skip`, `dtype`, `config`, `use_vmap` and
   `device`.

`create_sliding_window_causal_mask` follows the same recipe with
`sliding_window_causal_mask_function(config.sliding_window)` and passes `local_size=sliding_window`.
`create_chunked_causal_mask` uses `chunked_causal_mask_function` and `config.attention_chunk_size`,
and it accounts for left padding so chunks start at the real sequence start.
`create_bidirectional_mask` and `create_bidirectional_sliding_window_mask` are the encoder
variants.

`LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING` maps a layer type string (`full_attention`,
`sliding_attention`, `chunked_attention`, `linear_attention`, `conv`, and composite types such as
`compressed_sparse_attention`) to the builder. `create_masks_for_generate` uses that table to
pre-build one mask per layer type, or per layer index when layers of the same type have different
window sizes (`create_masks_per_layer`). Generation calls it; see §09.

### 9. Packed sequences, sliding window and chunked masks

Three patterns deserve their own note:

- Packed sequences: several independent examples share one batch row. Position ids restart at
  each sequence. The mask must block cross-sequence attention. `find_packed_sequence_indices`
  finds the boundaries, `remap_positions_for_packed_sequence` remaps indices to per-sequence
  positions, and `packed_sequence_mask_function` blocks different sequence ids. Flash Attention
  gets the same information as `cu_seqlens` from position ids.
- Sliding window: `sliding_window_overlay(s)` is intersected with causal. `sdpa_mask` can skip
  building the mask only when `kv_length < local_size`, because otherwise the window changes the
  pattern (`_ignore_causal_mask_sdpa` checks `local_attention_size`). Flash Attention gets
  `window_size` directly.
- Chunked attention: tokens attend only inside their chunk. Left padding shifts the chunk start,
  so `left_padding_tokens` is computed from the 2D mask and passed into the overlay.

### 10. The legacy layer: `modeling_attn_mask_utils.py`

This file is deprecated. Its own header says every class and function is superseded by
`masking_utils.py` and will be removed. `DEPRECATION_MESSAGE` names `AttentionMaskConverter` and
points to the new API.

What remains:

- `AttentionMaskConverter(is_causal, sliding_window)`, a dataclass with `to_causal_4d`, `to_4d`,
  `_make_causal_mask`, `_expand_mask`, `_unmask_unattended` and `_ignore_causal_mask_sdpa`.
  `to_4d` converts a 2D mask to a 4D additive mask and merges the causal mask. `_unmask_unattended`
  fixes fully-masked rows (left padding) so the memory-efficient SDPA kernel does not produce NaN.
- Free functions `_prepare_4d_causal_attention_mask`,
  `_prepare_4d_causal_attention_mask_for_sdpa`, `_prepare_4d_attention_mask`,
  `_prepare_4d_attention_mask_for_sdpa` and `_create_4d_causal_attention_mask`.

At this commit nothing else in `src/transformers` imports this module. It exists for external code
and older custom models. New code should use the `create_*_mask` functions.

### 11. RoPE: the registry, the variants and how it is applied

Rotary Position Embedding rotates pairs of dimensions of the query and key by an angle that depends
on the position. The angle per dimension comes from `inv_freq`, a vector of inverse wavelengths.

`modeling_rope_utils.py` holds `ROPE_INIT_FUNCTIONS`, the registry from a `rope_type` string to a
function `(config, device=None, seq_len=None, layer_type=None) -> (inv_freq, attention_factor)`:

| `rope_type` | function | idea |
|---|---|---|
| `linear` | `_compute_linear_scaling_rope_parameters` | compute the base frequencies, then divide by `factor`. Equivalent to dividing position ids. |
| `dynamic` | `_compute_dynamic_ntk_parameters` | NTK-aware: raise the base using `factor`, the current `seq_len` and `max_position_embeddings`. |
| `yarn` | `_compute_yarn_parameters` | blend extrapolated and interpolated frequencies with a ramp between `beta_slow` and `beta_fast`, plus an attention scaling `yarn_get_mscale`. |
| `longrope` | `_compute_longrope_parameters` | per-dimension `short_factor` or `long_factor` lists, chosen by `seq_len` against `original_max_position_embeddings`. |
| `llama3` | `_compute_llama3_parameters` | split frequencies by wavelength into low, medium and high bands, with `low_freq_factor`, `high_freq_factor` and a smooth interpolation in the middle. |
| `proportional` | `_compute_proportional_rope_parameters` | rotate only a fraction (`partial_rotary_factor`) of the dimensions and leave the rest unrotated. |

`default` is not in the registry. Each model's `RotaryEmbedding` class defines a static
`compute_default_rope_parameters` and uses it when `rope_type == "default"`. In Qwen3:

```python
@staticmethod
def compute_default_rope_parameters(config, **kwargs):
    base = config.rope_parameters["rope_theta"]
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    return inv_freq, 1.0
```

The second return value is `attention_scaling`, a factor applied to `cos` and `sin`. It is 1.0 for
most types and not 1.0 for YaRN and LongRoPE.

Two mechanisms make the variants work at runtime:

- `dynamic_rope_update` decorates the `RotaryEmbedding.forward`. When the rope type contains
  `"dynamic"`, `dynamic_frequency_update` recomputes `inv_freq` if `seq_len` grows past
  `max_seq_len_cached`, and restores the original frequencies when the sequence shrinks back below
  `original_max_seq_len`. For `"longrope"`, `longrope_frequency_update` swaps between the long and
  short frequency sets with `torch.where`, and copies in place so CUDA graphs keep their buffer
  addresses.
- `RotaryEmbeddingConfigMixin` (inherited by `PreTrainedConfig`) standardizes the old
  `rope_scaling`/`rope_theta` fields into one `rope_parameters` dict
  (`standardize_rope_params`) and validates them (`validate_rope`, dispatching to
  `_validate_<type>_rope_parameters`). `default_theta` is `10_000.0`. The module-level
  `rope_config_validation` at the bottom of `modeling_rope_utils.py` is deprecated and only calls
  those two methods.

How a model applies RoPE, in `models/qwen3/modeling_qwen3.py`:

```python
def forward(self, x, position_ids):
    freqs = position_ids[..., None].float() * self.inv_freq.to(x.device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * self.attention_scaling
    sin = emb.sin() * self.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
```

and:

```python
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

`rotate_half` splits the last dimension in two halves and returns `cat(-x2, x1)`. So the rotation
pairs dimension `i` with dimension `i + head_dim/2`. This is the "half" (NeoX) layout, not an
interleaved one. `cos` and `sin` have shape `(batch, seq, head_dim)` and are unsqueezed on the head
axis to broadcast. `Qwen3Model.forward` computes `position_embeddings = self.rotary_emb(hidden_states, position_ids)`
once per forward and passes the same tuple to every layer. Many models decorate
`apply_rotary_pos_emb` with `@use_kernel_forward_from_hub("rotary_pos_emb")`, so a Hub kernel can
replace the PyTorch version.

### 12. How `_attn_implementation` is chosen

The value flows through four stages:

1. Config creation. `from_pretrained(..., attn_implementation=...)` lands in
   `PreTrainedConfig.__init__` as `kwargs.pop("attn_implementation")`, assigned to the
   `_attn_implementation` property. The setter in `configuration_utils.py` stores it in
   `_attn_implementation_internal` and applies it recursively to sub-configs. A dict value maps
   keys (such as `text_config` or `vision_config`) to implementations, with the empty key `""` as
   the global default. This is documented in `docs/source/en/attention_interface.md`.
2. Model init. `PreTrainedModel.__init__` calls `_check_and_adjust_attn_implementation(config._attn_implementation, is_init_check=True)`
   and writes the result to `_attn_implementation_internal`.
3. Validation and fallback in `get_correct_attn_implementation`:
   - `None` becomes `"sdpa"`.
   - An unknown name raises `ValueError` with the list of valid names.
   - A `flash_attention_*` name calls `_flash_attn_can_dispatch`, which raises `ImportError` if the
     package or device is missing.
   - `flex_attention` checks `_flex_attn_can_dispatch`.
   - `sdpa` checks `_sdpa_can_dispatch` (the model must set `_supports_sdpa`). If SDPA is not
     available and the user did not explicitly ask for it, the result falls back to `"eager"`.
4. Flash fallback. Before validation, `_check_and_adjust_attn_implementation` checks the
   `FLASH_ATTENTION_COMPATIBILITY_MATRIX`. If the user requested `flash_attention_2/3/4` but the
   matching package is not installed, and the `kernels` library is available, it swaps in the Hub
   kernel from `FLASH_ATTN_KERNEL_FALLBACK` (for example `kernels-community/flash-attn2`). If that
   load also fails, `_flash_attn_can_dispatch` raises the proper `ImportError`. On a model that
   does not support Flash Attention at all, the error is a `ValueError`.

Two more rules: `output_attentions=True` forces `"eager"` (the setter raises otherwise), and
`model.set_attn_implementation("sdpa")` re-runs the same checks at runtime. The latter only works on
models whose module source uses `ALL_ATTENTION_FUNCTIONS.get_interface`, which
`_can_set_attn_implementation` detects by inspecting the source text.

### 13. The attention visualizer

`utils/attention_visualizer.py` is a small debugging aid. `AttentionMaskVisualizer(model_name)`
loads the config, resolves the base model class through `_get_model_class` (first `MODEL_MAPPING`,
then `MODEL_FOR_PRETRAINING_MAPPING`), and wraps it with a dummy linear layer so it can be created
without weights. Calling the object with a sentence tokenizes it, forces
`config._attn_implementation = "eager"`, creates a zero embedding, and calls `create_causal_mask`.
It then prints an ASCII grid: rows are query tokens, columns are key tokens, `■` means attend and
`⬚` means blocked. The diagonal is green. Image-token blocks are yellow. If the model has a
`sliding_window`, a second grid shows the window pattern. It is a teaching and debugging tool, not
part of the forward path.

## Key data structures

| name | type / location | main fields | meaning |
|---|---|---|---|
| `AttentionInterface` | `MutableMapping` subclass, `modeling_utils.py` | `_global_mapping`, `_local_mapping` (from `GeneralInterface`) | Registry from backend name to attention callable. `ALL_ATTENTION_FUNCTIONS` is the global instance. |
| `AttentionMaskInterface` | `GeneralInterface` subclass, `masking_utils.py` | `_global_mapping` | Registry from backend name to mask builder. `ALL_MASK_ATTENTION_FUNCTIONS` is the global instance. |
| mask function | `Callable[[int, int, Tensor, Tensor], Tensor]` | `batch_idx, head_idx, q_idx, kv_idx` | Returns a boolean: may this query attend to this key. Composable with `and_masks` / `or_masks`. |
| 4D SDPA mask | `torch.Tensor` | shape `(B, 1, Tq, Tk)`, `torch.bool` | True means attend. Returned by `sdpa_mask`. |
| 4D eager mask | `torch.Tensor` | shape `(B, 1, Tq, Tk)`, float | `0.0` means attend, `finfo(dtype).min` means block. Added to scores. |
| 2D padding mask | `torch.Tensor` | shape `(B, Tk)`, bool or int | 1 means a real token. The only mask Flash Attention uses. |
| `BlockMask` | `torch.nn.attention.flex_attention.BlockMask` | block structure | Compressed mask for Flex Attention. Type is faked as `torch.Tensor` when flex is unavailable. |
| `AttentionMaskConverter` | dataclass, `modeling_attn_mask_utils.py` | `is_causal: bool`, `sliding_window: int` | Deprecated converter with `to_4d` and `to_causal_4d`. |
| `FlashAttentionKwargs` | `TypedDict`, `modeling_flash_attention_utils.py` | `cu_seq_lens_q`, `cu_seq_lens_k`, `max_length_q`, `max_length_k` | The varlen metadata a model can pass to the FA backend. |
| `RopeParameters` | `TypedDict`, `modeling_rope_utils.py` | `rope_theta`, `rope_type`, `factor`, `partial_rotary_factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `attention_factor`, `mscale`, `mscale_all_dim`, `short_factor`, `long_factor`, `low_freq_factor`, `high_freq_factor`, `truncate`, `mrope_section` | The standardized RoPE configuration stored in `config.rope_parameters`. |
| `Qwen3RotaryEmbedding` | `nn.Module`, `models/qwen3/modeling_qwen3.py` | `rope_type`, `inv_freq` (buffer), `original_inv_freq`, `attention_scaling`, `max_seq_len_cached`, `original_max_seq_len` | Computes `cos`/`sin`; the dynamic decorator may update `inv_freq` in the forward. |
| `Qwen3Attention` | `nn.Module` | `head_dim`, `num_key_value_groups`, `scaling`, `attention_dropout`, `is_causal`, `sliding_window`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm` | The attention layer itself. Passes itself as `module` to the backend. |

## Pseudocode

Simplified. Not runnable. Names follow the source.

```python
# 1. The model side (Qwen3Model.forward + Qwen3Attention.forward), simplified
def model_forward(input_ids, attention_mask, cache, position_ids):
    embeds = embed(input_ids)
    masks = {"full_attention": create_causal_mask(config, embeds, attention_mask, cache, position_ids)}
    if has_sliding_layers:
        masks["sliding_attention"] = create_sliding_window_causal_mask(config, embeds, attention_mask, cache, position_ids)
    cos, sin = rotary_emb(embeds, position_ids)
    for layer in layers:
        hidden = layer(hidden, masks[layer.type], (cos, sin), cache)
    return norm(hidden)


def attention_forward(hidden, mask, position_embeddings, cache):
    q = q_proj(hidden).view(B, T, Hq, D).transpose(1, 2)
    k = k_proj(hidden).view(B, T, Hkv, D).transpose(1, 2)
    v = v_proj(hidden).view(B, T, Hkv, D).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    k, v = cache.update(k, v, layer_idx)
    fn = ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)
    out, weights = fn(self, q, k, v, mask, dropout=dropout, scaling=scaling, sliding_window=sliding_window)
    return o_proj(out.reshape(B, T, Hq * D)), weights
```

```python
# 2. Mask creation (create_causal_mask -> sdpa_mask), simplified
def create_causal_mask(config, inputs_embeds, attention_mask, cache, position_ids):
    if not config.is_causal:
        return create_bidirectional_mask(...)
    layer_idx = find_first_full_attention_index(cache)
    early, mask, packed, q_len, kv_len, q_off, kv_off = _preprocess_mask_arguments(
        config, inputs_embeds, attention_mask, cache, position_ids, layer_idx)
    if early:
        return mask                       # already 4D, paged cache, or unknown backend
    fn = causal_mask_function
    if or_mask_function is not None:  fn = or_masks(fn, or_mask_function)
    if and_mask_function is not None: fn = and_masks(fn, and_mask_function)
    if packed is not None:
        fn = remap_positions_for_packed_sequence(fn, position_ids.expand(B, -1))
        fn = and_masks(fn, packed_sequence_mask_function(packed))
    return ALL_MASK_ATTENTION_FUNCTIONS[config._attn_implementation](
        batch_size=B, q_length=q_len, kv_length=kv_len, q_offset=q_off, kv_offset=kv_off,
        mask_function=fn, attention_mask=mask, allow_is_causal_skip=..., dtype=dtype, device=device)


def sdpa_mask(batch_size, q_length, kv_length, mask_function, attention_mask, ...):
    padding_mask = prepare_padding_mask(attention_mask, kv_length, kv_offset)
    if allow_is_causal_skip and _ignore_causal_mask_sdpa(padding_mask, q_length, kv_length, ...):
        return None                      # sdpa will use is_causal=True
    if padding_mask is not None:
        mask_function = and_masks(mask_function, padding_mask_function(padding_mask))
    b = arange(batch_size)[:, None, None, None]
    h = arange(1)[None, :, None, None]
    q = (arange(q_length) + q_offset)[None, None, :, None]
    kv = (arange(kv_length) + kv_offset)[None, None, None, :]
    return mask_function(b, h, q, kv).expand(batch_size, -1, q_length, kv_length)
```

```python
# 3. Flash Attention padded -> varlen, simplified
def flash_forward(q, k, v, mask, q_len, is_causal):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)   # (B, T, H, D)
    if mask is not None:
        indices, cu_k, max_k = _get_unpad_data(mask)
        k, v = index_first_axis(k, indices), index_first_axis(v, indices)
        if q_len == mask.shape[-1]:
            q = index_first_axis(q, indices)
            cu_q, max_q = cu_k, max_k
        elif q_len == 1:
            cu_q, max_q = arange(B + 1), 1
        else:
            q, indices_q, cu_q, max_q, _ = unpad_input(q, mask[:, -q_len:])
        out = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                                    max_seqlen_q=max_q, max_seqlen_k=max_k, causal=is_causal)
        return pad_input(out, indices_q, B, q_len)
    return flash_attn_func(q, k, v, causal=is_causal)
```

## Knobs

| knob | where it is read | effect |
|---|---|---|
| `attn_implementation` (init arg, or `config._attn_implementation`) | `configuration_utils.py` setter, `modeling_utils.py` `_check_and_adjust_attn_implementation` | Chooses the backend. String or dict per sub-config. Default `sdpa`, with a fallback to `eager`. |
| `config.is_causal` | `create_causal_mask`, `create_sliding_window_causal_mask` | False switches to a bidirectional mask. Can also be passed per forward call (documented in `attention_interface.md`). |
| `config.sliding_window` | `create_sliding_window_causal_mask`, `Qwen3Attention.__init__` | Window size for sliding layers. Required by the sliding mask builder. |
| `config.attention_chunk_size` | `create_chunked_causal_mask` | Chunk size for chunked attention. |
| `config.attention_dropout` | `Qwen3Attention.forward` | Dropout probability passed to the backend (eager applies it, SDPA and FA2 also accept it). |
| `config.head_dim`, `num_attention_heads`, `num_key_value_heads` | `Qwen3Attention.__init__` | Set `head_dim`, `num_key_value_groups` and `scaling`. |
| `config.rope_parameters` (`rope_type`, `rope_theta`, `factor`, `partial_rotary_factor`, `beta_fast`, `beta_slow`, `attention_factor`, `mscale`, `mscale_all_dim`, `original_max_position_embeddings`, `short_factor`, `long_factor`, `low_freq_factor`, `high_freq_factor`, `truncate`) | `modeling_rope_utils.py` compute functions, `RotaryEmbeddingConfigMixin.validate_rope` | Selects and configures the RoPE variant. `rope_theta` defaults to `10000.0`. |
| `output_attentions` | `configuration_utils.py` setter; backend kwargs | Forces `eager`. Other backends warn or return `None` for weights. |
| `TRANSFORMERS_SDPA_FORCE_GQA` | `integrations/sdpa_attention.py`, `use_gqa_in_sdpa` | Forces `enable_gqa=True` in SDPA. |
| `FLASH_ATTENTION_DETERMINISTIC` | `_process_flash_attention_kwargs` | `"1"` requests deterministic FA kernels when supported. |
| `TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS` | FA varlen max lengths | Lets `torch.compile` capture scalar outputs (documented in `_process_flash_attention_kwargs`). |
| `model.set_attn_implementation(name)` | `modeling_utils.py` | Changes the backend after loading. |
| `allow_all_kernels` | `set_attn_implementation`, `_check_and_adjust_attn_implementation` | Allows Hub kernels outside `kernels-community`. |

## How it connects

- From §01 (entrypoints and configuration): `attn_implementation`, `is_causal`, `sliding_window`,
  `rope_parameters` and the other config fields. The `_attn_implementation` property lives in
  `configuration_utils.py`.
- From §02 (PreTrainedModel and the modeling core): `PreTrainedModel.__init__` runs the attention
  check. `ALL_ATTENTION_FUNCTIONS` is exported from `modeling_utils.py`.
- To §06 (Qwen3 and Qwen3-MoE): this section uses Qwen3 as the concrete example. §06 describes
  the whole model.
- To §09 (generation): `generate` calls `create_masks_for_generate`, and pre-built masks are
  passed to the forward.
- To §10 (continuous batching): `paged|eager` and the paged Flash path.
- To §11 (KV caches): `cache.get_mask_sizes` and `cache.get_query_offset` give the mask builder
  `kv_length`, `q_offset` and `kv_offset`. `StaticCache` returns a tensor offset for static
  sliding windows, which is why `sdpa_mask` has tensor-offset branches.
- To §12 (training): `attention_dropout` matters in eager, and `output_attentions` forces eager.
- To §13 (quantization and hardware): Hub kernels and device-specific paths (XPU, NPU, MPS).

What this subsystem gives other parts: a single callable contract, so a model layer never imports a
kernel directly, and a single mask builder, so a model never builds a 4D tensor by hand.

## Not confirmed

- `prepare_fa2_from_position_ids` does not exist at this commit. The function with this job is
  `prepare_fa_kwargs_from_position_ids` in `modeling_flash_attention_utils.py`. It may be an older
  name or a name from another version.
- `compute_default_rope_parameters` is not defined in `modeling_rope_utils.py` at this commit. Each
  model's `RotaryEmbedding` defines it as a static method (for example
  `Qwen3RotaryEmbedding.compute_default_rope_parameters`).
- `docs/source/en/attention_interface.md` lists `paged|flash_attention_3`, `paged|flash_attention_2`
  and `paged|sdpa` as backends, but `AttentionInterface._global_mapping` only contains
  `paged|eager` at this commit. `paged_attention_forward` (in `integrations/flash_paged.py`) and
  `sdpa_attention_paged_forward` (in `integrations/sdpa_paged.py`) exist but are marked deprecated.
  I could not confirm from the code how the doc's paged names are resolved today.
- The exact behavior of every Hub kernel variant is not confirmed. The code inspects each kernel's
  signature at load time, so the supported kwargs differ per kernel.
- The `axial` rope type appears in the `RopeParameters` docstring and validation (`default_rope_type`),
  but it has no entry in `ROPE_INIT_FUNCTIONS` at this commit. I could not confirm where its
  frequencies are computed.
