# 11. KV caches

> Scope: `src/transformers/cache_utils.py`, `docs/source/en/cache_explanation.md`, `docs/source/en/kv_cache.md`, and the cache call sites in `src/transformers/generation/utils.py`, `src/transformers/masking_utils.py` and `src/transformers/models/qwen3/modeling_qwen3.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
    GEN["generate()"] --> PREP["_prepare_cache_for_generation()"]
    PREP --> SEL{"cache_implementation"}
    SEL -->|"None or dynamic"| DYN["DynamicCache"]
    SEL -->|"offloaded"| DYNOFF["DynamicCache with offloading"]
    SEL -->|"static or offloaded_static"| STA["StaticCache"]
    SEL -->|"quantized"| QUA["QuantizedCache"]
    DYN --> WRAP{"is_encoder_decoder?"}
    DYNOFF --> WRAP
    STA --> WRAP
    QUA --> WRAP
    WRAP -->|"yes"| ENDEC["EncoderDecoderCache"]
    ENDEC --> LAYERS["layers: one cache layer per model layer"]
    WRAP -->|"no"| LAYERS
    LAYERS --> UPD["Cache.update(key_states, value_states, layer_idx)"]
    LAYERS --> MSK["Cache.get_mask_sizes(query_length, layer_idx)"]
    UPD --> ATT["attention backend"]
    MSK --> MASKC["masking_utils"]
    MASKC --> ATT
```

- A `Cache` is a container. It holds one small cache object per model layer.
- Each layer cache stores keys and values for its attention layer, plus optional linear-attention state.
- A dynamic layer grows by concatenation. A static layer writes into a fixed buffer.
- `update()` returns the keys and values that attention must read. They are not always the stored ones.
- `get_mask_sizes()` tells the mask code how many keys exist and where the first one sits.

## What this part does

A decoder-only model predicts one token at a time. At step `t` it computes attention over tokens `1..t`. Without a cache, every step recomputes the key and value projections of all past tokens. That work repeats, and the attention matrix grows with the square of the sequence length.

The cache removes the repeat. Each layer keeps the keys and values it already computed. A new token only computes its own query, key and value. Attention then reads the cached keys and values and appends the new ones.

The docs state the trade-off in `docs/source/en/cache_explanation.md`: without caching the attention cost per step is quadratic in the sequence length; with caching it is linear, while memory grows linearly.

The tensors have a fixed layout. For one layer, the cache stores:

```
keys:   [batch_size, num_kv_heads, seq_len, head_dim]
values: [batch_size, num_kv_heads, seq_len, head_dim]
```

`Qwen3Attention` builds these shapes in `src/transformers/models/qwen3/modeling_qwen3.py`. `k_proj` outputs `num_key_value_heads * head_dim`. The result is viewed as `(*input_shape, -1, head_dim)` and then transposed to `[batch, heads, seq, dim]`. The cache receives exactly that tensor in `cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)`.

A simple size formula is `2 * num_layers * num_kv_heads * head_dim * bytes_per_element` per token. For 32 layers, 8 KV heads, head dimension 128 and bfloat16, that is 128 KiB per token, or 2 GiB for 16k tokens. The factor 2 is for keys and values.

The main entry points are:

- `Cache` and its subclasses in `src/transformers/cache_utils.py`, which is the container and the public API.
- `CacheLayerMixin` and its subclasses, which do the actual storage.
- `GenerationMixin._prepare_cache_for_generation` in `src/transformers/generation/utils.py`, which builds the cache.
- `Cache.get_mask_sizes`, which `src/transformers/masking_utils.py` calls to size the masks.
- `Cache.update`, which each attention module calls during the forward pass.

The output is threefold: the keys and values for attention, the mask sizes, and the position bookkeeping (`get_seq_length`, `get_query_offset`).

## File map

| path | what it does |
|---|---|
| `src/transformers/cache_utils.py` | The whole subsystem: layer classes, the `Cache` container, `DynamicCache`, `StaticCache`, `QuantizedCache`, `EncoderDecoderCache`, `MtpCache`, `DFlashCache`. |
| `docs/source/en/cache_explanation.md` | Explains why a cache exists, the attention shapes, and how layers store K/V. |
| `docs/source/en/kv_cache.md` | User guide: cache types, offloading, quantization, crop, prefix caching, iterative generation. |
| `src/transformers/generation/utils.py` | Builds the cache in `generate()`, sizes static caches, selects the compile path, crops and reorders the cache. |
| `src/transformers/generation/configuration_utils.py` | `GenerationConfig` fields `cache_implementation`, `cache_config`, `max_cache_len`, `compile_config`, and the `CompileConfig` class. |
| `src/transformers/masking_utils.py` | Converts `(kv_length, kv_offset)` from the cache into attention masks. |
| `src/transformers/modeling_utils.py` | `get_compiled_call`, `_default_compile_config`, and `_skip_keys_device_placement = ["cache"]`. |
| `src/transformers/models/qwen3/modeling_qwen3.py` | The real call site: `Qwen3Attention.forward` calls `cache.update`, `Qwen3Model.forward` builds masks from the cache. |
| `src/transformers/models/qwen3/configuration_qwen3.py` | Declares `layer_types` and `sliding_window` for the model. |
| `src/transformers/configuration_utils.py` | The layer type names, the legacy remapping, and `get_head_shapes`. |
| `src/transformers/integrations/heterogeneity/configuration_utils.py` | `per_layer_config`, the per-layer config view that cache builders read. |
| `src/transformers/utils/generic.py` | Backward-compatible renaming of `past_key_values` and `cache_params` to `cache`. |
| `src/transformers/integrations/executorch.py` | Export wrappers that require a `StaticCache`. Covered in §14. |
| `src/transformers/exporters/exporter_dynamo.py` | Registers `Cache` subclasses as pytree nodes for `torch.export`. Covered in §14. |
| `src/transformers/generation/continuous_batching/cache.py` | `PagedAttentionCache`, a different paged cache for continuous batching. Covered in §10. |
| `src/transformers/models/xlstm/modeling_xlstm.py` | `xLSTMCache`, a model-specific cache outside the `Cache` API. |
| `src/transformers/models/reformer/modeling_reformer.py` | `ReformerDynamicCache`, the last class that still uses `_seen_tokens`. |
| `tests/utils/test_cache_utils.py` | Tests for every layer type, mask sizes, compile, export, crop and offload. |

## How it works, step by step

The sequence below is the main path for one decode step. It shows how one `Cache` object serves both the mask code and the attention code.

```mermaid
sequenceDiagram
    participant G as generate
    participant M as Qwen3Model
    participant K as masking_utils
    participant C as Cache
    participant L as CacheLayerMixin
    participant A as Qwen3Attention
    G->>M: forward(input_ids, cache, attention_mask)
    M->>K: create_causal_mask(cache=cache)
    K->>C: get_mask_sizes(query_length, layer_idx)
    C->>L: get_mask_sizes(query_length)
    L-->>K: kv_length, kv_offset
    M->>A: decoder layer forward
    A->>C: update(key_states, value_states, layer_idx)
    C->>L: update(key_states, value_states)
    L-->>A: keys, values
    A-->>M: attn_output
    M-->>G: logits, cache
```

### Why a cache exists: what is recomputed without one

Take one attention layer. Its input is a hidden state of shape `[batch, seq, hidden]`. It projects to queries, keys and values. With causal attention, the key and value of a past token never change when a later token arrives. So the layer can keep them.

Without a cache, step `t` projects all `t` tokens again, builds a `t x t` score matrix, and throws away everything except the last row. With a cache, step `t` projects one token, builds a `1 x t` score row, and appends one key and one value.

The cache is per layer, because each layer has its own keys and values. `docs/source/en/cache_explanation.md` says it directly: attention is calculated independently in each layer, and caching is done on a per-layer basis.

The cache is for inference only. The same doc carries a warning: caching during training may cause unexpected errors.

### The Cache base class

`Cache` in `src/transformers/cache_utils.py` is mostly a list of layer caches plus shared bookkeeping. Its constructor takes `layers`, a list of `CacheLayerMixin`, `LinearAttentionCacheLayerMixin` or `DummyLayer` objects. It also accepts `offloading` and `offload_only_non_sliding`.

The main fields are:

- `layers`: the per-layer cache objects. For `DynamicCache` they can also be appended at runtime.
- `layer_class_to_replicate`: a deprecated class used to append a new layer on each `update` with a new index. `@deprecate_kwarg("layer_class_to_replicate", version="5.32.0")` marks it.
- `offloading`: a bool. When true, layers move between CPU and device.
- `only_non_sliding`: a bool. When true, sliding-window layers stay on the device.
- `prefetch_stream`: a `torch.Stream` used to copy the next layer to the device in the background.

Older versions of the library kept a single `_seen_tokens` counter on the cache. At commit 810061e it no longer exists in `src/transformers/cache_utils.py`. Each layer now tracks its own `cumulative_length`. The only `_seen_tokens` left in the tree is in `ReformerDynamicCache` (`src/transformers/models/reformer/modeling_reformer.py`), which does not use the `Cache` API.

The same is true for `get_max_cache_shape`. At this commit the method is called `get_max_length()`.

The container API is:

- `update(key_states, value_states, layer_idx, *args, **kwargs)`: dispatch to one layer.
- `get_seq_length(layer_idx=0)`: logical number of seen tokens in a layer.
- `get_max_length(layer_idx=None)`: capacity of a layer, or the maximum over all layers, or `-1`.
- `get_mask_sizes(query_length, layer_idx)`: `(kv_length, kv_offset)` for the mask code.
- `get_query_offset(layer_idx=0)`: the absolute position of the first query.
- `crop(tokens_to_remove)`, `reorder_cache(beam_idx)`, `batch_repeat_interleave(repeats)`, `batch_select_indices(indices)`.
- `offload(layer_idx)` and `prefetch(layer_idx)`.
- `reset()`, `early_initialization(...)`, `activate_past_recording(...)`, `restrict_compile_config(...)`.
- Properties `is_compileable`, `is_initialized`, `is_croppable`, `is_sliding`, `is_linear`, `is_dummy`, `batch_size`.
- `update_conv_state`, `update_recurrent_state`, `get_conv_state`, `get_recurrent_state` for linear-attention layers.
- `update_compressed_states` and `get_compression_tail` for compressed layers.

`__len__` returns the number of layers. For `DynamicCache` that count is only complete after a forward pass through all layers.

### The update contract, precisely

This is the most important interface in the subsystem.

`Cache.update` has the signature `update(key_states, value_states, layer_idx, *args, **kwargs)`. The layer method has the same signature without `layer_idx`.

The contract is:

1. `layer_idx` selects the layer object. If `layers` is short and `layer_class_to_replicate` is set, `Cache.update` appends new layers until `layer_idx` exists.
2. The layer may initialize its storage here. This is lazy initialization. The first call fixes device, dtype, batch size, number of heads and head dimension. `StaticLayer.lazy_initialization` reads `key_states.shape[:2]`, `key_states.shape[-1]` and `value_states.shape[-1]`. Key and value dimensions can differ, as in MLA models.
3. The layer stores the new states. Storage may be shorter than the input. `DynamicSlidingWindowLayer` keeps only the last `sliding_window - 1` tokens.
4. The method returns `(keys, values)`. Attention must use these tensors. They are not always the stored tensors. A sliding layer returns the full concatenation, including tokens it did not keep.
5. It never returns `None` for an attention layer. `DummyLayer.update` raises `NotImplementedError`, except when both inputs are `None`. That exception exists so that a `DynamicCache` can be rebuilt in DDP.
6. It has side effects. `cumulative_length` grows, `is_initialized` becomes true, and for static layers the preallocated tensors are mutated in place.

The shapes in the returned tensors are `[batch, num_kv_heads, kv_len, head_dim]`. `kv_len` can be larger than the stored length.

In `Qwen3Attention.forward`, the call is `cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)`. The extra `kwargs` dict is forwarded to the layer. Most layers ignore it.

### Dynamic layers: append and grow

`DynamicLayer` is the default. `is_compileable` is `False`. `update` does:

```python
self.keys = torch.cat([self.keys, key_states], dim=-2)
self.values = torch.cat([self.values, value_states], dim=-2)
return self.keys, self.values
```

Initialization creates empty tensors with the right dtype and device. `get_seq_length` returns `keys.shape[-2]`, or `0` before the first update. `get_max_length` returns `-1`, because there is no maximum. `get_mask_sizes(query_length)` returns `(seq_len + query_length, 0)`.

`reset` drops the tensors instead of zeroing them, because `update` grows them by concatenation.

`DynamicSlidingWindowLayer` extends this class. It keeps `cumulative_length`, the total seen tokens, and `sliding_window`. After concatenating, it stores only `full[:, :, -sliding_window + 1 :, :]`, but returns the full states. It keeps `window - 1` tokens because the newly returned token is part of the tensor the next query attends to.

Its `get_mask_sizes` is more subtle. If the window is not full, it returns `(cumulative_length + query_length, 0)`. If it is full, it returns `(sliding_window - 1 + query_length, cumulative_length - sliding_window + 1)`. The second value is the offset: key index `i` in the returned tensor is absolute position `i + offset`.

### Static layers: preallocate, write in place, ring buffer

`StaticLayer` is built for `torch.compile` and `torch.export`. `is_compileable` is `True`.

The first update allocates the full buffer: `[batch, heads, max_cache_len, head_dim]` for keys and values. `max_cache_len` comes from the constructor. `torch._dynamo.mark_static_address` tags the buffers and the `cumulative_length` tensor as fixed addresses, so compiled graphs and CUDA graphs do not break on in-place writes. The call is skipped while tracing, because tracing does not support it.

`cumulative_length` is deliberately a tensor, not a Python int. A changing Python int would trigger a recompile. A tensor can change value in place.

`update` computes `cache_position = torch.arange(kv_length) + cumulative_length`, adds `kv_length` in place, and writes with `index_copy_`. A fallback path uses advanced indexing for devices such as MPS where `index_copy_` is not implemented. It returns the whole buffer, filled or not.

`StaticSlidingWindowLayer` is a ring buffer. Its capacity is `min(sliding_window, max_cache_len)`. Position `p` is written in slot `p % capacity`. Nothing moves when the buffer wraps. For single-token decoding, `get_mask_sizes` returns the capacity and a per-slot offset tensor. The offset of slot `s` is `(cumulative_length - s) // capacity * capacity`. The mask code then maps each slot back to its true position. Attention does not care about key order, so the ring order is fine.

For multi-token updates the layer first returns the keys in order, oldest to newest, by rolling the buffer with `in_order`. It returns the window followed by the new states. This lets the attention kernel apply its own causal and sliding-window logic.

The buffer is only croppable if the window never slid, that is, `max_cache_len <= sliding_window`. Otherwise `is_croppable` is false, because the overwritten states are gone.

### Compressed layers: pooled streams and a tail

`DynamicCompressedLayer` and `StaticCompressedLayer` serve layer types `indexed_attention`, `compressed_sparse_attention` and `heavily_compressed_attention`. These are listed in `ALL_COMPRESSED_CACHES`.

A compressed layer stores more than keys. It stores "states" per named stream, usually `"indexer"`. Each stream holds pooled groups of tokens plus a tail of the current, incomplete group. With `group_size=4`, tokens `A B C D E F` give compressed `[pool(ABCD), pool(EF00)]` and tail `[E, F, 0, 0]`.

`update_compressed_states(states, attention_mask, query_length, group_size, name, tail, groups)` writes new candidates after the completed groups. Incomplete groups may be overwritten. Completed groups are never overwritten. The static variant allocates once and updates in place to keep static addresses.

`crop` handles speculative decoding. When `record_past` is active, the layer keeps a `compression_history` of raw candidates. A negative crop finds the accepted boundary and restores the incomplete group.

`DynamicSlidingWindowCompressedLayer` and `StaticSlidingWindowCompressedLayer` combine both behaviors through cooperative `super()` calls. They keep a sliding window of keys and a full-context compressed stream.

### Quantized layers

`BaseQuantizedLayer` extends `DynamicLayer` but does not keep plain keys and values. It keeps `_quantized_keys` and `_quantized_values` in a backend-specific layout, plus `cumulative_length` for the sequence length. `is_croppable` is `False`.

`QuantizedLayer` adds a residual window. It has `nbits`, `axis_key`, `axis_value`, `q_group_size` and `residual_length`, default 128. On each update:

1. Dequantize the stored states.
2. Concatenate them with the residual keys and the new keys.
3. If the residual length plus the new tokens reaches `residual_length`, quantize the whole result and empty the residual.
4. Otherwise keep the new tokens in the residual.

This is why the cache returns dequantized keys to attention: attention always reads full precision. Only storage is quantized.

Beam reordering is deferred. `reorder_cache` saves `_pending_beam_idx` and reorders the residual. The quantized states are reordered on the next `update`, after dequantization, to avoid a lossy round trip.

`QuantoQuantizedLayer` uses optimum-quanto. It accepts 2 or 4 bits, and axis 0 or -1. `HQQQuantizedLayer` uses HQQ. It accepts 1, 2, 3, 4 or 8 bits, and axis 0 or 1. Both raise `ImportError` if the backend is missing.

`Fp8QuantizedLayer` extends `BaseQuantizedLayer` directly. It stores keys and values as `torch.float8_e4m3fn` with one scale per tensor. The scale is calibrated on the first update and frozen. New states are quantized with the same scale and appended. There is no residual and no re-quantization, so it can append cheaply.

`QuantizedCache` builds one quantized layer per hidden layer, and rejects any layer type other than `full_attention`.

### Linear attention and hybrid layers

Some layers have no per-token keys and values. Mamba-style, gated linear attention and similar layers keep a convolution state and a recurrent state instead.

`LinearAttentionCacheLayerMixin` defines this interface. A layer can hold several states: `number_of_states`, with dicts `conv_states`, `recurrent_states`, `is_conv_states_initialized`, `is_recurrent_states_initialized`, `has_previous_state` and `conv_kernel_size`. The length is `cumulative_length_linear`, a tensor.

`LinearAttentionLayer` implements it. `update_conv_state` keeps the last `conv_kernel_size` values of the causal convolution input, and returns the full concatenation so the convolution sees its left context. `update_recurrent_state` copies the new recurrent state in place, to preserve the static address. When `record_past` is active, it saves the intermediate states so that `crop` can restore an earlier one.

The hybrid layer classes combine both worlds in one object:

- `LinearAttentionAndFullAttentionLayer`
- `LinearAttentionAndSlidingWindowAttentionLayer`
- `LinearAttentionAndStaticFullAttentionLayer`
- `LinearAttentionAndStaticSlidingWindowAttentionLayer`

They inherit from `LinearAttentionLayer` and from an attention layer. The `lazy_initialization` override inspects the arguments to decide which parent to initialize. `reset`, `crop` and `reorder_cache` call both parents. `get_seq_length` delegates to the attention parent.

`DummyLayer` stores nothing. It is used for layers with no attention, such as pure MoE layers, and for layers that consume the KV of another layer. It keeps `keys = None` and `values = None`, so code does not need `is not None` checks everywhere.

### Cache subclasses: what each adds

`DynamicCache` is the default. With a `config`, it reads `layer_types` and builds one dynamic layer per model layer through `get_layer_types_and_kwargs`. Without a config it can be built from DDP data. Its `__iter__` yields `(keys, values, sliding_window_tensor)` per layer. Building it without a config or DDP data logs a deprecation warning and will raise from v5.32.0.

`StaticCache` builds fixed layers from the config, with `max_cache_len` per layer. It is the cache for compile and export.

`QuantizedCache` is described above.

`EncoderDecoderCache` wraps two caches, `self_attention_cache` and `cross_attention_cache`. It tracks `is_updated` per cross-attention layer. Its `__iter__` yields 6-tuples. It is used by encoder-decoder models such as Whisper.

`MtpCache` extends `DynamicCache` for multi-token prediction. MTP depth `k` runs `k+1` tokens ahead, so `get_query_offset` adds `layer_idx + 1`, and `get_mask_sizes` adds the same value to the offset.

`DFlashCache` extends `DynamicCache` for the DFlash drafter. During one forward, the hidden states that make queries and the ones that make keys and values have different lengths. The cache shifts lengths by `_previous_number_of_accepted_tokens`, set with `set_previous_accepted_tokens`.

`KVSharingDict` is not a cache. It is a `UserDict` that shares KV tensors between layers. It inherits from `UserDict` so that FSDP2 helpers do not treat it as a plain dict. Its `to()` method moves data in place, because a device map usually groups contiguous layers.

`SlidingWindowCache` is now only an alias: `SlidingWindowCache = StaticCache`. The comment says it was removed in transformers v5.

### How generate() chooses a cache

The decision lives in `GenerationMixin._prepare_cache_for_generation` in `src/transformers/generation/utils.py`.

The valid strings are defined in `src/transformers/generation/configuration_utils.py`:

```python
STATIC_CACHE_IMPLEMENTATIONS = ("static", "offloaded_static")
DYNAMIC_CACHE_IMPLEMENTATIONS = ("dynamic", "offloaded", "quantized")
DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS = (
    "sliding_window", "hybrid", "hybrid_chunked",
    "offloaded_hybrid", "offloaded_hybrid_chunked",
)
```

`GenerationConfig` also accepts `"paged"`, which is not in `ALL_CACHE_IMPLEMENTATIONS` because it switches to continuous batching (see §10).

The method has three escape routes:

1. The user passed `cache=`. It is kept. Passing both `cache` and `cache_implementation` raises. Passing a tuple raises.
2. `use_cache=False`. Nothing is built.
3. The model does not support the default cache. `_supports_default_dynamic_cache` excludes reformer, minimax, xlnet, rwkv and xlstm, with special cases for MiniMax M2 and M3.

Then:

- `"offloaded"` sets `offloading=True` on the dynamic cache.
- Any static implementation calls `_prepare_static_cache`.
- `"quantized"` builds `QuantizedCache` from `cache_config`, default backend `"quanto"`.
- Anything else, including `None` and `"dynamic"`, builds `DynamicCache(config=...)`.

For encoder-decoder models, a plain cache is wrapped in `EncoderDecoderCache` with a new cross-attention cache.

`_prepare_static_cache` has two important details. First, it sizes the cache with `max(max_cache_len, self._previous_max_cache_length)`, so a later call with a longer prompt or a larger `max_new_tokens` reuses the same buffer instead of forcing a recompilation. Second, it sets `_previous_max_cache_length` on the model.

`max_cache_len` from the config is only valid for static implementations. `GenerationConfig.validate()` warns otherwise. The batch size for static caches is `max(num_beams, num_return_sequences) * batch_size`, because beam search keeps several copies.

`max_cache_length` itself comes from `generation_config.max_length - 1`, plus the input length when `inputs_embeds` is used.

### The compile path

Compilation is decided by `_valid_auto_compile_criteria`. It requires:

- `disable_compile` to be false.
- A supported device: cuda, xpu, neuron, tpu or mps, or `compile_config._compile_all_devices`.
- `cache.is_compileable`, and the exact type of the decoder cache must not be `DynamicCache`.
- A compileable quantizer, if one is set.
- No CPU offload and no disk offload in the device map.

`Cache.is_compileable` is `all(layer.is_compileable for layer in layers)`, and `False` when the list is empty. Dynamic attention layers are not compileable. Static layers are. Linear-attention layers are. Dummy layers are.

The comment in the code explains the exception: for a Mamba-only model even a `DynamicCache` is compileable, but `generate` should not always compile.

If compilation is on, `_get_model_forward` calls `get_compiled_call` in `src/transformers/modeling_utils.py`, which wraps `self.__call__` with `torch.compile`. Before that, `cache.restrict_compile_config` can override options. For example, a layer that is recording past states cannot use CUDA graphs, so `mode` is set to `None` with a warning.

When the cache is compileable, `prepare_inputs_for_generation` also builds the 4D attention mask in advance through `create_masks_for_generate`. That avoids building it inside the compiled region.

### Sliding-window and hybrid caches in practice

A "hybrid" cache is not one class. It is a `Cache` whose `layers` list mixes types. `get_layer_types_and_kwargs` decides the type of each layer:

- A layer config with `sliding_window` becomes `sliding_attention`.
- A layer config with `attention_chunk_size` becomes `chunked_attention`.
- Otherwise it is `full_attention`.

`layer_types` from the config, when present, wins. Two rewrites follow. Layers whose `kv_sharing_modes` entry is `"reuse"` become `"dummy"`. Layers named `"moe"` or `"mlp"` also become `"dummy"`.

Real examples:

- Gemma2 alternates `sliding_attention` and `full_attention` (`src/transformers/models/gemma2/configuration_gemma2.py`).
- Qwen3 uses `max_window_layers` to decide which layers slide (`src/transformers/models/qwen3/configuration_qwen3.py`).
- Qwen3-Next uses `linear_attention` for most layers and `full_attention` every 4th layer (`src/transformers/models/qwen3_next/configuration_qwen3_next.py`).
- Zamba2 and Inkling use `"hybrid"` and `"hybrid_sliding"` layer types, which mix attention and recurrent state in one layer object.

The two mappings, `DYNAMIC_LAYER_TYPE_MAPPING` and `STATIC_LAYER_TYPE_MAPPING`, turn each name into a class. `"chunked_attention"` maps to the sliding layer because the mask, not the storage, carries the chunk pattern. `"indexed_attention"` maps to the compressed layer.

Different layers in one cache can have different lengths. That is why `get_mask_sizes` takes a `layer_idx`, and why `find_first_full_attention_index` exists: when no index is given, the mask code uses the first full-attention layer as the reference.

### Offloading

Offloading trades speed for memory. Only the current layer stays on the device. The others live on CPU.

`CacheLayerMixin.offload()` moves `keys` and `values` to CPU with `non_blocking=True`. `prefetch()` moves them back to the layer device with `non_blocking=True`.

`Cache.update` coordinates the copies:

1. The default stream waits for the prefetch stream, so the prefetched tensors are ready.
2. The prefetch stream waits for the default stream, so earlier copies to CPU are finished before memory is reused.
3. `prefetch(layer_idx + 1)` starts the copy of the next layer on the side stream.
4. The layer update runs.
5. `offload(layer_idx)` sends the current layer back to CPU.

`prefetch` and `offload` skip dummy layers and linear-attention layers. When `only_non_sliding` is true they also skip sliding-window layers, because those are small. The defaults differ: `Cache` and `StaticCache` use `True`, `DynamicCache` uses `False`.

`docs/source/en/kv_cache.md` warns about a throughput drop. It also shows how to fall back to an offloaded cache after an out-of-memory error.

### Beam search, batching and cropping

Beam search keeps several hypotheses per input. When it selects the surviving beams, every layer must reorder its batch dimension. `Cache.reorder_cache(beam_idx)` calls `index_select(0, beam_idx)` on each layer's stored tensors. Quantized layers defer this, as described above.

`batch_repeat_interleave(repeats)` and `batch_select_indices(indices)` serve contrastive search and similar strategies that expand or prune the batch. `EncoderDecoderCache` only allows them on dynamic sub-caches.

`crop(tokens_to_remove)` rolls the cache back. The argument is negative: `-3` removes three tokens. Positive values raise in every layer class. `DynamicLayer.crop` slices the tensors. `StaticLayer.crop` only lowers `cumulative_length`, so the next update overwrites stale slots. Sliding and linear layers need `activate_past_recording()` first, because they discarded the old states.

`crop(0)` is not always a no-op. For sliding and linear layers it can drop states the next forward will not read, which frees memory. `docs/source/en/kv_cache.md` explains this.

`generate` uses crop in two places. `DeferredStopCheck` calls `crop(0)` on each non-final step and `crop(-1)` at the end, to undo the extra forward it ran to hide a synchronization point. Assisted decoding crops rejected draft tokens.

### Position bookkeeping: from cache_position to cumulative_length

Older versions of the library passed a `cache_position` tensor through `generate` and every model forward. It held the absolute positions of the new tokens. The generation loop incremented it. Models used it to index static caches and to build position ids and masks.

At commit 810061e, `cache_position` has been removed from the library. The only place that still creates it is a backward-compatibility branch in `prepare_inputs_for_generation` (`src/transformers/generation/utils.py`), for remote-code models whose forward still declares the argument. It even logs a warning that the argument has been removed.

The information moved into the cache:

- `get_seq_length(layer_idx)` gives the number of past tokens. Models use it to build `position_ids`. `Qwen3Model.forward` does `past_seen_tokens = cache.get_seq_length()` and then `torch.arange(inputs_embeds.shape[1]) + past_seen_tokens`.
- `get_query_offset(layer_idx)` gives the absolute position of the first query. It equals `get_seq_length` except for `MtpCache` and `DFlashCache`.
- `get_mask_sizes(query_length, layer_idx)` gives the mask length and the key offset.

The reason models need this instead of slicing the cache by length is simple: the tensor length is not the number of tokens. For a `StaticLayer`, `keys.shape[-2]` is the preallocated `max_cache_len`. For a sliding layer it is the window. For a compressed layer it is the pooled capacity. Only `cumulative_length` knows how many tokens were really seen. And only the mask offset knows where slot `i` lives in the sequence. That is why `StaticSlidingWindowLayer` returns a tensor offset, one value per slot.

### Backward compatibility

The library is mid-migration from `past_key_values` to `cache`.

- Model forwards and `prepare_inputs_for_generation` are decorated with `@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")`. Qwen3's decoder layer and attention both carry it.
- `_rename_kwargs_for_bc` in `src/transformers/utils/generic.py` renames `past_key_values` or `cache_params` to `cache` for `ModelOutput` constructors, and raises if both are given.
- `_BCCacheNameMeta` makes that rename work through the dataclass `__init__` of every `ModelOutput` subclass.
- `DynamicCache.__iter__` still yields per-layer tuples, now of three items. `EncoderDecoderCache.__iter__` yields six-item tuples, and its constructor accepts 4- or 6-item DDP tuples.
- `SlidingWindowCache` is kept as an alias of `StaticCache`.
- `PretrainedConfig` is kept as an alias of `PreTrainedConfig`.

The older conversion helpers `from_legacy_cache` and `to_legacy_cache` do not exist at this commit. A search over the repository finds no definition or use.

## Key data structures

### The Cache family

| class | defined in | what it adds |
|---|---|---|
| `Cache` | `src/transformers/cache_utils.py` | Container of layers plus update, mask, crop, reorder, offload and compile API. |
| `CacheLayerMixin` | `cache_utils.py` | Abstract base for one attention layer. |
| `LinearAttentionCacheLayerMixin` | `cache_utils.py` | Abstract base for one linear-attention layer. |
| `DynamicCache` | `src/transformers/cache_utils.py` | Default, grows by concatenation. |
| `StaticCache` | `src/transformers/cache_utils.py` | Fixed buffers for compile and export. |
| `QuantizedCache` | `src/transformers/cache_utils.py` | Compressed storage with a quantization backend. |
| `EncoderDecoderCache` | `src/transformers/cache_utils.py` | Self-attention and cross-attention pair. |
| `MtpCache` | `src/transformers/cache_utils.py` | Shifts offsets per MTP depth. |
| `DFlashCache` | `src/transformers/cache_utils.py` | Shifts lengths by accepted draft tokens. |
| `KVSharingDict` | `src/transformers/cache_utils.py` | Shared KV tensors between layers. |
| `PagedAttentionCache` | `src/transformers/generation/continuous_batching/cache.py` | Paged cache for continuous batching, outside the `Cache` API. |
| `xLSTMCache` | `src/transformers/models/xlstm/modeling_xlstm.py` | Model-specific RNN state cache. |
| `ReformerDynamicCache` | `src/transformers/models/reformer/modeling_reformer.py` | Model-specific bucket cache. |

### The layer classes

| layer | layer types it serves | storage |
|---|---|---|
| `DynamicLayer` | `full_attention` | Growing tensors, concatenation. |
| `DynamicSlidingWindowLayer` | `sliding_attention`, `chunked_attention` | Growing tensors, trimmed to `sliding_window - 1`. |
| `DynamicCompressedLayer` | `indexed_attention` | Pooled streams plus tail. |
| `DynamicSlidingWindowCompressedLayer` | `compressed_sparse_attention`, `heavily_compressed_attention` | Sliding KV plus full compressed streams. |
| `StaticLayer` | `full_attention` | Fixed buffer, in-place writes. |
| `StaticSlidingWindowLayer` | `sliding_attention`, `chunked_attention` | Fixed ring buffer. |
| `StaticCompressedLayer` | `indexed_attention` | Fixed pooled streams plus tail. |
| `StaticSlidingWindowCompressedLayer` | `compressed_sparse_attention`, `heavily_compressed_attention` | Fixed ring buffer plus compressed streams. |
| `QuantizedLayer` | `full_attention` only | Quantized groups plus residual window. |
| `QuantoQuantizedLayer` | `full_attention` only | Quanto int2 or int4. |
| `HQQQuantizedLayer` | `full_attention` only | HQQ int1 to int8. |
| `Fp8QuantizedLayer` | `full_attention` only | FP8 with a frozen per-tensor scale. |
| `LinearAttentionLayer` | `linear_attention`, `conv` | Conv and recurrent states. |
| `LinearAttentionAndFullAttentionLayer` | `hybrid` | Both, dynamic. |
| `LinearAttentionAndSlidingWindowAttentionLayer` | `hybrid_sliding` | Both, dynamic sliding. |
| `LinearAttentionAndStaticFullAttentionLayer` | `hybrid` | Both, static. |
| `LinearAttentionAndStaticSlidingWindowAttentionLayer` | `hybrid_sliding` | Both, static. |
| `DummyLayer` | `dummy` | Nothing. |

### Main fields and methods

| member | type | meaning |
|---|---|---|
| `Cache.layers` | list | One cache object per model layer. |
| `Cache.offloading` | bool | Move layers between CPU and device. |
| `Cache.only_non_sliding` | bool | Keep sliding layers on the device while offloading. |
| `Cache.prefetch_stream` | `torch.Stream` | Side stream for prefetch. |
| `CacheLayerMixin.keys`, `.values` | `torch.Tensor | None` | Stored states, `[B, H_kv, T, D]`. |
| `CacheLayerMixin.is_initialized` | bool | Storage exists. |
| `CacheLayerMixin.is_compileable` | class bool | Safe for `torch.compile`. |
| `CacheLayerMixin.is_croppable` | bool or property | `crop` can restore the state exactly. |
| `CacheLayerMixin.supports_early_init` | class bool | Can be initialized before the first forward. |
| `DynamicSlidingWindowLayer.cumulative_length` | int | Total tokens seen. |
| `StaticLayer.cumulative_length` | `torch.Tensor` | Total tokens seen, in-place. |
| `StaticLayer.max_cache_len` | int | Buffer capacity. |
| `StaticSlidingWindowLayer.slots` | `torch.Tensor` | Ring slot indices. |
| `BaseQuantizedLayer._quantized_keys`, `._quantized_values` | backend tensors | Quantized storage. |
| `QuantizedLayer.residual_length` | int | Full-precision tail capacity. |
| `LinearAttentionCacheLayerMixin.conv_states` | dict | Convolution states per state index. |
| `LinearAttentionCacheLayerMixin.recurrent_states` | dict | Recurrent states per state index. |
| `Cache.update(k, v, layer_idx)` | method | Store and return `(keys, values)`. |
| `Cache.get_mask_sizes(q_len, layer_idx)` | method | Return `(kv_length, kv_offset)`. |
| `Cache.get_seq_length(layer_idx)` | method | Logical seen tokens. |
| `Cache.get_max_length(layer_idx)` | method | Capacity, or `-1`. |
| `Cache.get_query_offset(layer_idx)` | method | Absolute position of the first query. |
| `Cache.crop(tokens)` | method | Roll back, negative only for some layers. |
| `Cache.reorder_cache(beam_idx)` | method | Reorder the batch for beam search. |
| `Cache.early_initialization(...)` | method | Allocate before the first forward. |

## Pseudocode

Simplified. The real code is in `src/transformers/cache_utils.py`.

```python
class DynamicLayer:
    def update(self, k_new, v_new, *args, **kwargs):
        if not self.is_initialized:
            self.keys = empty(k_new.dtype, k_new.device)
            self.values = empty(v_new.dtype, v_new.device)
            self.is_initialized = True
        self.keys = cat([self.keys, k_new], dim=-2)        # [B, H_kv, T, D]
        self.values = cat([self.values, v_new], dim=-2)
        return self.keys, self.values


class StaticLayer:
    def update(self, k_new, v_new, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(k_new, v_new)          # allocate once
        n = k_new.shape[-2]
        pos = arange(n, device=self.device) + self.cumulative_length
        self.cumulative_length.add_(n)                      # in place, static address
        self.keys.index_copy_(2, pos, k_new)                # write in place
        self.values.index_copy_(2, pos, v_new)
        return self.keys, self.values                      # full buffer


class StaticSlidingWindowLayer:
    def update(self, k_new, v_new, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(k_new, v_new)
        n = k_new.shape[-2]
        full = None
        if n > 1:                                          # prefill or multi-token
            full = cat([self.in_order(self.keys), k_new], dim=-2)
        pos = (arange(n, device=self.device)[-self.max_cache_len:] + self.cumulative_length)
        pos = pos % self.max_cache_len                     # ring buffer
        self.keys.index_copy_(2, pos, k_new[..., -self.max_cache_len:, :])
        self.values.index_copy_(2, pos, v_new[..., -self.max_cache_len:, :])
        self.cumulative_length.add_(n)
        return full if n > 1 else (self.keys, self.values)
```

```python
def prepare_cache_for_generation(model, generation_config, model_kwargs, batch_size, max_cache_len):
    if model_kwargs.get("cache") is not None:
        return                                          # user gave one
    if generation_config.use_cache is False:
        return                                          # no cache asked
    if not model.supports_default_dynamic_cache():
        return                                          # model builds its own

    text_config = model.config.get_text_config(decoder=True)
    impl = generation_config.cache_implementation

    if impl in ALL_STATIC_CACHE_IMPLEMENTATIONS:
        if generation_config.max_cache_len is not None:
            max_cache_len = max(max_cache_len, generation_config.max_cache_len)
        batch = max(generation_config.num_beams, generation_config.num_return_sequences) * batch_size
        model_kwargs["cache"] = StaticCache(
            config=text_config,
            max_cache_len=max(max_cache_len, model._previous_max_cache_length),
            offloading="offloaded" in impl,
        )
    elif impl == "quantized":
        model_kwargs["cache"] = QuantizedCache(**generation_config.cache_config)
    else:                                               # None, "dynamic", "offloaded"
        model_kwargs["cache"] = DynamicCache(
            config=text_config,
            offloading=(impl == "offloaded"),
        )
```

```python
def preprocess_mask(q_len, cache, layer_idx):
    q_offset = cache.get_query_offset(layer_idx)          # first query position
    kv_length, kv_offset = cache.get_mask_sizes(q_len, layer_idx)
    return q_len, kv_length, q_offset, kv_offset


def dynamic_full_mask_sizes(self, q_len):
    return self.get_seq_length() + q_len, 0


def dynamic_sliding_mask_sizes(self, q_len):
    is_full = self.cumulative_length >= self.sliding_window
    kv_offset = max(self.cumulative_length - self.sliding_window + 1, 0)
    if is_full:
        kv_length = self.sliding_window - 1 + q_len
    else:
        kv_length = self.cumulative_length + q_len
    return kv_length, kv_offset


def static_sliding_mask_sizes(self, q_len):
    kv_offsets = (self.cumulative_length - self.slots) // self.max_cache_len * self.max_cache_len
    return self.max_cache_len, kv_offsets
```

## Knobs

| knob | where | effect |
|---|---|---|
| `cache_implementation` | `GenerationConfig`; read in `generation/utils.py` `_prepare_cache_for_generation` | Selects dynamic, static, offloaded, quantized or paged. |
| `cache_config` | `GenerationConfig`; read at `generation/utils.py` line 2359 | Dict for `QuantizedCache`: `backend`, `nbits`, `axis_key`, `axis_value`, `q_group_size`, `residual_length`. |
| `max_cache_len` | `GenerationConfig`; read at `generation/utils.py` line 2341 | Static capacity ceiling. Warned about for non-static caches. |
| `use_cache` | `GenerationConfig`; read at `generation/utils.py` lines 2312 and 3040 | False skips cache creation and passes `use_cache=False` to the model. |
| `compile_config` | `GenerationConfig.compile_config`; read at `generation/utils.py` lines 2494 and 2520 | `CompileConfig` with `fullgraph`, `dynamic`, `backend`, `mode`, `options`. |
| `disable_compile` | `GenerationConfig`; read at `generation/utils.py` line 2488 | Forces the eager path. |
| `prefill_chunk_size` | `GenerationConfig`; read at `generation/utils.py` line 2348 | Chunked prefill compiles prefill, so the static cache is early-initialized. |
| `num_beams`, `num_return_sequences` | `GenerationConfig`; read at `generation/utils.py` line 2343 | Scale the static cache batch size. |
| `is_assistant`, `num_assistant_tokens` | `GenerationConfig`; read at `generation/utils.py` lines 2380-2383 | Activates past recording so the draft cache can be rolled back. |
| `use_mtp` | `GenerationConfig`; read in `candidate_generator.py` | Builds an `MtpCache` for multi-token prediction. |
| `speculation_type` | `GenerationConfig`; read in `candidate_generator.py` | `"dflash"` builds a `DFlashCache`. |
| `offloading`, `offload_only_non_sliding` | `DynamicCache` and `StaticCache` constructors | Direct control when the user builds the cache. Defaults: `only_non_sliding` False for dynamic, True for static. |
| `layer_class_to_replicate` | `Cache` constructor, deprecated since 5.32.0 | Append layers lazily. |
| `sliding_window`, `attention_chunk_size`, `layer_types` | Model config; read in `cache_utils.get_layer_types_and_kwargs` | Decide each layer's cache class. |
| `kv_sharing_modes` | Model config; read in `cache_utils.get_layer_types_and_kwargs` | `"reuse"` turns a layer into a `DummyLayer`. |
| `number_of_conv_states` | Model config; read in `cache_utils.get_layer_types_and_kwargs` | Number of conv and recurrent states in a linear layer. |
| `TOKENIZERS_PARALLELISM` | Set to `"0"` at `generation/utils.py` line 2528 | Side effect when compilation is enabled. |

## How it connects

- **§05 Attention: the interface, the backends and the masks.** `Cache.update` returns the K and V tensors that every attention backend consumes. `masking_utils._preprocess_mask_arguments` calls `cache.get_query_offset` and `cache.get_mask_sizes` to build causal, sliding-window and chunked masks. The sliding-window attention backend also receives the `sliding_window` size from the model.
- **§06 One model family end to end: Qwen3 and Qwen3-MoE.** `Qwen3Attention.forward` is the concrete `cache.update` caller. `Qwen3Model.forward` creates a `DynamicCache` if none was given, derives `position_ids` from `cache.get_seq_length()`, and builds one mask per layer type from the cache.
- **§09 Generation: the generate() loop.** `generate` calls `_prepare_cache_for_generation` before the prefill, passes `cache` in `model_kwargs`, and keeps it across decode steps. `DeferredStopCheck` crops it.
- **§10 Decoding strategies, logits processors and continuous batching.** Beam search calls `reorder_cache`. Assisted decoding uses `activate_past_recording`, `crop` and `MtpCache` or `DFlashCache`. Continuous batching uses the separate `PagedAttentionCache` in `generation/continuous_batching/cache.py`.
- **§02 PreTrainedModel and the modeling core.** `ModelOutput` accepts `past_key_values=` and `cache_params=` for backward compatibility, and `cache` is excluded from device placement in `modeling_utils.py`.
- **§13 Quantization and hardware integrations.** `QuantoQuantizedLayer` and `HQQQuantizedLayer` depend on optimum-quanto and HQQ.
- **§14 Pipelines, CLI, distributed, exporters and the remaining edges.** `torch.export` needs `StaticCache`. Exporters register every `Cache` subclass as a pytree node in `src/transformers/exporters/exporter_dynamo.py`, and `integrations/executorch.py` wraps models with `TorchExportableModuleWithStaticCache` or `TorchExportableModuleWithHybridCache`.
- **§04 Auto classes and the model registry.** `Cache`, `DynamicCache`, `StaticCache`, `QuantizedCache` and `EncoderDecoderCache` are exported from the top-level package.

## Not confirmed

- Older versions of the library had `_seen_tokens` and `get_max_cache_shape` on the `Cache` base class. Neither exists at commit 810061e. The per-layer `cumulative_length` and `get_max_length()` replaced them. `SinkCache` and a standalone `HybridCache` class are also absent; the only `HybridCache` name is `TorchExportableModuleWithHybridCache` in the export integration.
- I did not run the test suite. All behavior claims come from reading the code and docstrings, not from execution.
- The memory savings of offloading and quantization are not measured here. `docs/source/en/kv_cache.md` describes them qualitatively.
- `MtpCache` and `DFlashCache` were read at their definitions and call sites, but I did not run `generate(use_mtp=True)` or `speculation_type="dflash"` end to end.
- The compressed layers serve indexed, compressed-sparse and heavily-compressed attention. I read their class code and the mask consumer, but not every model that uses them.
- The exact semantics of the quantization `axis` argument are delegated to optimum-quanto and HQQ. The code passes the value through unchanged. The docs recommend axis 0 for quanto and axis 1 for HQQ.
- I did not check which `torch` version is installed, so the `torch.Stream()` versus `torch.cuda.Stream()` branch in `Cache.__init__` was read but not exercised.
