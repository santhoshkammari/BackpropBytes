# 06. Attention backends and paged attention kernels

> Scope: `vllm/v1/attention/` (backend base, selector, registry, all backends, metadata builders, ops), `vllm/model_executor/layers/attention/`, `vllm/model_executor/layers/attention_layer_base.py`, `vllm/model_executor/layers/mla.py`, `vllm/model_executor/layers/sparse_attn_indexer.py`, `vllm/model_executor/layers/sparse_mqa_indexer.py`, `vllm/vllm_flash_attn/`, `csrc/attention/`, `csrc/cache_kernels.cu`. Docs checked: `docs/design/attention_backends.md`, `docs/design/paged_attention.md`. Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    M["Model layer, e.g. LlamaAttention"] --> A["Attention.forward()"]
    A --> U1["unified_kv_cache_update custom op"]
    A --> U2["unified_attention_with_output custom op"]
    FC["ForwardContext: attn_metadata, slot_mapping"] --> U1
    FC --> U2
    U1 --> W["impl.do_kv_cache_update()"]
    W --> RC["reshape_and_cache_flash CUDA kernel"]
    RC --> KV["Paged KV cache tensor of this layer"]
    U2 --> F["impl.forward()"]
    KV --> F
    F --> FA["FLASH_ATTN: flash_attn_varlen_func"]
    F --> FI["FLASHINFER: wrappers or TRTLLM kernels"]
    F --> TR["TRITON_ATTN: unified_attention kernel"]
    F --> MLA["MLA backends: forward_mha and forward_mqa"]
    SEL["selector.get_attn_backend()"] --> A
    B["AttentionMetadataBuilder.build()"] --> FC
```

A model calls one `Attention` layer per transformer block.
The layer does two things at forward time.
First, it writes the new K and V of each token into the paged KV cache.
Second, it calls the selected backend kernel, which reads K and V back from the cache through the block table.
The backend was chosen once at layer construction by the selector.
The per-step metadata (query offsets, sequence lengths, block table) is built by the backend's metadata builder before the model runs.

## What this part does

Attention is the only place in a transformer where tokens look at other tokens.
In vLLM, the past K and V of every request live in a **paged KV cache**.
"Paged" means the cache is cut into fixed-size **blocks** (pages) of N tokens.
A request owns a list of block numbers, called its **block table** row.
The blocks of one request do not need to be next to each other in memory.
This is the idea from the original PagedAttention paper.

This subsystem has these jobs:

1. Give models one simple layer (`Attention`, `MLAAttention`, and some variants) that hides all kernels.
2. Pick one **backend** (a kernel family such as FlashAttention, FlashInfer, Triton, or an MLA kernel) for each layer.
3. Turn the scheduler's batch into **attention metadata** that the kernel needs.
4. Write new K/V into the right cache **slots** (slot = block number × block size + offset in block).
5. Run attention for a batch that mixes **prefill** tokens (many new tokens per request) and **decode** tokens (one or a few new tokens per request).

What goes in:

- `query`, `key`, `value` tensors for all scheduled tokens of the step, flattened into one long token dimension.
- The per-layer KV cache tensor (bound to the layer at startup).
- Per-step metadata: `query_start_loc`, `seq_lens`, `block_table_tensor`, `slot_mapping`, and more.

What comes out:

- The attention output, shape `[num_tokens, num_heads * head_size_v]`.
- A side effect: the KV cache now holds this step's K and V.

Important facts at this commit:

- The old CUDA kernels `paged_attention_v1` / `paged_attention_v2` (`csrc/attention/attention_kernels.cu`) are gone. `docs/design/paged_attention.md` says this in a warning at the top, and `grep` finds no CUDA `paged_attention` in `csrc/` except under `csrc/rocm/`. Paged attention now happens inside the backend kernels (FlashAttention, FlashInfer, Triton `unified_attention`, MLA kernels). They all accept a block table.
- Cascade attention is gone. `AttentionMetadataBuilder.build()` still takes `common_prefix_len`, but its docstring says "Deprecated and always 0". `grep -i cascade` in `vllm/v1/attention/` finds nothing.
- There is no `VLLM_ATTENTION_BACKEND` environment variable in `vllm/envs.py`. The override is the config field `AttentionConfig.backend`.

## File map

| Path | What it does |
|---|---|
| `vllm/model_executor/layers/attention/attention.py` | `Attention` layer; `unified_kv_cache_update` and `unified_attention_with_output` custom ops; `get_attention_context()` |
| `vllm/model_executor/layers/attention_layer_base.py` | `AttentionLayerBase` ABC: `bind_kv_cache()`, `get_attn_backend()`, `get_kv_cache_config()` |
| `vllm/model_executor/layers/attention/mla_attention.py` | `MLAAttention` layer, MLA math notes, `MLACommonBackend`, `MLACommonMetadata`, `MLACommonMetadataBuilder`, MLA custom ops |
| `vllm/model_executor/layers/mla.py` | `MultiHeadLatentAttentionWrapper`: MLA pre-processing (low-rank projections, RoPE, indexer), then calls `MLAAttention`, then `o_proj` |
| `vllm/model_executor/layers/attention/sparse_mla_attention.py` | Shared prefill path and metadata for sparse MLA backends |
| `vllm/model_executor/layers/attention/sparse_mla_mask.py` | Mask functions (`dense_mask_mod`, `offset_dense_mask_mod`) for sparse MLA |
| `vllm/model_executor/layers/attention/cross_attention.py` | `CrossAttention` for encoder-decoder models; own slot mapping for encoder K/V |
| `vllm/model_executor/layers/attention/encoder_only_attention.py` | `EncoderOnlyAttention`: no KV cache, non-causal |
| `vllm/model_executor/layers/attention/prefill_prefix_lm_attention.py` | `PrefillPrefixLMAttention`: decoder with KV cache, but `causal=False` |
| `vllm/model_executor/layers/attention/chunked_local_attention.py` | `ChunkedLocalAttention`: attention inside fixed chunks (virtual batches) |
| `vllm/model_executor/layers/attention/rswa_attention.py` | `RSWAAttention`: reference sliding window; only changes the KV cache manager |
| `vllm/model_executor/layers/attention/static_sink_attention.py` | `StaticSinkAttention`: fixed sink tokens |
| `vllm/model_executor/layers/attention/mm_encoder_attention.py` | `MMEncoderAttention`: cache-free attention for vision/audio encoders |
| `vllm/model_executor/layers/attention/kv_transfer_utils.py` | `maybe_transfer_kv_layer` decorator: KV connector load/save around one layer |
| `vllm/model_executor/layers/sparse_attn_indexer.py` | `SparseAttnIndexer` custom op: scores past tokens, writes top-k indices for sparse MLA (DeepSeek V3.2/V4 style) |
| `vllm/model_executor/layers/sparse_mqa_indexer.py` | `SparseMQAIndexer`: DeepSeek V4.1 indexer that scores only candidate blocks |
| `vllm/v1/attention/backend.py` | Core ABCs: `AttentionBackend`, `AttentionImpl`, `MLAAttentionImpl`, `AttentionMetadataBuilder`, `CommonAttentionMetadata`, `AttentionCGSupport`, `AttentionType` |
| `vllm/v1/attention/selector.py` | `get_attn_backend()`, `AttentionSelectorConfig`, `get_mamba_attn_backend()` |
| `vllm/v1/attention/backends/registry.py` | `AttentionBackendEnum` (name → class path), `MambaAttentionBackendEnum`, `register_backend()` |
| `vllm/v1/attention/backends/utils.py` | Shared helpers: `split_decodes_and_prefills()`, KV layout resolution, local-attention virtual batches, fast-prefill backend wrapper |
| `vllm/v1/attention/backends/fa_utils.py` | `get_flash_attn_version()`, FA feature checks, `reshape_and_cache_flash` import |
| `vllm/v1/attention/backends/flash_attn.py` | `FLASH_ATTN` backend (FA2/FA3/FA4) |
| `vllm/v1/attention/backends/flashinfer.py` | `FLASHINFER` backend and `CAKE` variant |
| `vllm/v1/attention/backends/triton_attn.py` | `TRITON_ATTN` backend |
| `vllm/v1/attention/backends/mla/*.py` | MLA decode backends, sparse MLA backends, DSA indexer backends |
| `vllm/v1/attention/backends/mla/prefill/*.py` | MLA prefill backends and their selector (`get_mla_prefill_backend()`) |
| `vllm/v1/attention/backends/composite.py` | `create_composite_attention_backend()`: route each batch to one of two child backends |
| other `vllm/v1/attention/backends/*.py` | ROCm, XPU, CPU, quantized-KV and special backends (see the backend table below) |
| `vllm/v1/attention/backends/{mamba,mamba2,gdn,linear,short_conv}_attn.py` | State-space "attention" backends (covered in the SSM section, listed here only for completeness) |
| `vllm/v1/attention/ops/triton_unified_attention.py` | Triton paged attention kernel `kernel_unified_attention` (2D and split-K 3D) plus `reduce_segments` |
| `vllm/v1/attention/ops/triton_attention_helpers.py` | Shared Triton helpers, e.g. `find_seq_idx()` binary search on `query_start_loc` |
| `vllm/v1/attention/ops/merge_attn_states.py` | Merge two partial attention results with their log-sum-exp (LSE) |
| `vllm/v1/attention/ops/paged_attn.py` | `PagedAttention.split_kv_cache()` and `write_to_paged_cache()` (classic `[B,H,D/x,N,x]` layout) |
| `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`, `prefix_prefill.py` | Triton prefill-with-context kernel and ROCm paged decode dispatch |
| `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` | Triton version of the cache-write kernel (also per-token-head quant) |
| `vllm/v1/attention/ops/flashmla.py`, `dcp*.py`, `pcp.py`, `shardq.py` | FlashMLA wrappers; context-parallel helpers |
| other `vllm/v1/attention/ops/*` | Quantized-KV kernels (TurboQuant, UltraQuant, INT4), ROCm kernels, ViT wrappers |
| `vllm/vllm_flash_attn/flash_attn_interface.py` | Python front end of vLLM's FlashAttention fork: `flash_attn_varlen_func()`, `get_scheduler_metadata()`, FA2/FA3/FA4 availability |
| `csrc/cache_kernels.cu` | `reshape_and_cache`, `reshape_and_cache_flash`, `concat_and_cache_mla`, gather/convert kernels |
| `csrc/attention/merge_attn_states.cu` | CUDA merge of partial attention states |
| `csrc/attention/mla/` | CUTLASS SM100 MLA decode kernel (`sm100_cutlass_mla_kernel.cu`) |
| `csrc/attention/dsa/` | Top-k and fused MQA-logits + top-k kernels for DeepSeek sparse attention |
| `csrc/attention/dcp_utils/` | Decode context parallel gather and LSE-reduce kernels |
| `csrc/attention/octave_*`, `octave_rdna4/` | AMD "Octave" quantized KV cache kernels |
| `csrc/rocm/attention_kernels.cuh` | The only remaining classic paged attention kernel (`paged_attention_rocm`) |

## How it works, step by step

### 1. The layer a model calls: `Attention.__init__()`

File: `vllm/model_executor/layers/attention/attention.py` → class `Attention(nn.Module, AttentionLayerBase)`.

A model builds it with `num_heads`, `head_size`, `scale`, `num_kv_heads`, and optional extras (sliding window, ALiBi, logits soft cap, sinks, `attn_type`).
The constructor does these steps in order:

1. **Pick the KV cache dtype.** It starts from `cache_config.cache_dtype`. A quantized checkpoint can set it (`quant_config.get_kv_cache_dtype()`, or an llm-compressor `kv_cache_scheme` forces `"fp8"` when the user said `auto`). A sliding-window layer can use `cache_config.sliding_window_cache_dtype`. `kv_cache_dtype_skip_layers` can turn quantization off for some layers.
2. **Pick the backend.** If the model did not pass `attn_backend`, it calls `get_attn_backend(head_size, dtype, kv_cache_dtype, use_mla=False, has_sink, use_mm_prefix, use_per_head_quant_scales, attn_type, has_sliding_window)` from `vllm/v1/attention/selector.py`.
3. **Build the impl.** `impl_cls = self.attn_backend.get_impl_cls()`, then `self.impl = impl_cls(num_heads, head_size, scale, num_kv_heads, alibi_slopes, sliding_window, kv_cache_dtype, logits_soft_cap, attn_type, kv_sharing_target_layer_name, **extra_impl_args)`.
4. **Register the layer.** It stores itself in `compilation_config.static_forward_context[prefix]`. Later, the custom ops find the layer by this name.
5. **Choose the call style.** `self.use_direct_call = not current_platform.opaque_attention_op()`. CUDA, ROCm, XPU and CPU all return `True` for `opaque_attention_op()`, so on these platforms attention runs as opaque `torch.ops.vllm.*` custom ops.
6. **Set a placeholder cache.** `self.kv_cache = torch.tensor([])`. The real tensor comes later through `bind_kv_cache()` (base class `AttentionLayerBase`).
7. **Prepare query quantization.** If the impl says `supports_quant_query_input` and the KV cache is FP8 or NVFP4, it creates `self.query_quant = QuantFP8(...)`.

The layer also answers the KV cache manager.
`Attention.get_kv_cache_config()` returns a `FullAttentionManager.layer_config(AttentionSpec(...))` for full attention, or a `SlidingWindowManager.layer_config(...)` for sliding-window layers.
Encoder and encoder-only layers return `None`, because they keep no KV cache.

### 2. Forward time: `Attention.forward()`

At forward time the model calls `self.attn(q, k, v)`.
`Attention.forward()` does this:

1. If `query_quant` is set, quantize `query` to FP8 (a plain torch op, so `torch.compile` can fuse it).
2. Allocate `output` with shape `[num_tokens, num_heads * head_size_v]`.
3. Reshape to heads: `query → [T, num_heads, head_size]`, `key → [T, num_kv_heads, head_size]`, `value → [T, num_kv_heads, head_size_v]`.
4. **Write K/V into the cache** (only if the backend sets `forward_includes_kv_cache_update = False`, the layer does not share a KV cache with an earlier layer, and `key`/`value` are not `None`):
   `kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(key, value, encoded_layer_name)`.
5. **Run attention**:
   `torch.ops.vllm.unified_attention_with_output(query, key, value, output, encoded_layer_name, kv_cache_dummy_dep=...)`.
6. Return `output.view(-1, hidden_size)`.

The `kv_cache_dummy_dep` is an empty tensor.
It exists only to create a data dependency.
This dependency stops `torch.compile` from moving the attention call before the cache write.

Why two custom ops and not Python code?
`unified_attention_with_output` is listed in `CompilationConfig._attention_ops` (`vllm/config/compilation.py`).
These ops are **splitting ops**: piecewise CUDA graph capture cuts the model graph at each attention call.
The parts between attention calls are captured as CUDA graphs.
The attention call itself can stay eager, because its metadata changes every step.

### 3. Inside the custom ops

Both ops call `get_attention_context(layer_name)`.
It reads the global `ForwardContext` (`vllm/forward_context.py`) and returns four things:

- `attn_metadata`: `forward_context.attn_metadata[layer_name]` (for spec decode it can be a list; index 0 is the base model).
- `attn_layer`: `forward_context.no_compile_layers[layer_name]` (this is `static_forward_context`).
- `kv_cache`: `attn_layer.kv_cache`.
- `layer_slot_mapping`: `forward_context.slot_mapping[layer_name]`.

`unified_kv_cache_update()` then calls `attn_layer.impl.do_kv_cache_update(attn_layer, key, value, kv_cache, layer_slot_mapping)`.

`unified_attention_with_output()` calls `self.impl.forward(self, query, key, value, kv_cache, attn_metadata, output=output, ...)`.
It has two decorators, in this order (the order matters, see `vllm/compilation/breakable_cudagraph.py`):

- `@eager_break_during_capture` (outer): inside a breakable CUDA graph capture, it ends the current graph segment, runs attention eagerly, and starts a new segment.
- `@maybe_transfer_kv_layer` (inner, `kv_transfer_utils.py`): if a KV connector is active (disaggregated prefill), it calls `connector.wait_for_layer_load(layer_name)` before attention and `connector.save_kv_layer(layer_name, kv_cache, attn_metadata)` after.

### 4. Writing K/V: `slot_mapping` and `reshape_and_cache_flash`

The **slot mapping** is one int64 per scheduled token.
It says where that token's K/V goes in the cache.
It is computed on the GPU by `_compute_slot_mappings_kernel` in `vllm/v1/worker/gpu/block_table.py`:

```
block_index  = position // block_size
block_number = block_table[req, block_index]
slot         = block_number * block_size + position % block_size
```

Padding tokens (for CUDA graphs) get `PAD_SLOT_ID` (`-1`).
There is one slot mapping per KV cache group.
`build_slot_mappings_by_layer()` in `vllm/v1/worker/utils.py` maps each layer name to its group's slot mapping.

For `FLASH_ATTN`, `FlashAttentionImpl.do_kv_cache_update()` does:

```python
key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                        self.kv_cache_dtype, layer._k_scale, layer._v_scale)
```

`reshape_and_cache_flash` is the C++ op `reshape_and_cache_flash()` in `csrc/cache_kernels.cu`.
It launches `reshape_and_cache_flash_kernel` with one CUDA thread block per token:

- `slot_idx = slot_mapping[token_idx]`; if `slot_idx < 0`, return (padding token).
- `block_idx = slot_idx / block_size`, `block_offset = slot_idx % block_size`.
- Destination = `key_cache + block_idx * block_stride + block_offset * page_stride`.
- If heads are contiguous (NHD layout) and there is one scale, it copies all `num_heads * head_size` values with vector stores.
- Otherwise (HND layout or per-head scales), each warp copies one head.
- `CopyWithScaleOp` casts or scales to FP8 when the cache dtype is FP8.

The op uses `slot_mapping.size(0)` as the token count, not `key.size(0)`.
This is on purpose: `key` can be padded for CUDA graphs, while the slot mapping holds only real tokens (comment by `woosuk` in the code).
NVFP4 caches go to a separate `reshape_and_cache_nvfp4_dispatch` (SM100+ only).
Asymmetric K/V head sizes use `reshape_and_cache_flash_kernel_asym`.

The older `reshape_and_cache` kernel (classic layout `key_cache [B, H, D/x, N, x]`, `value_cache [B, H, D, N]`) still exists.
It is called only from `PagedAttention.write_to_paged_cache()` in `vllm/v1/attention/ops/paged_attn.py`, which is used by the ROCm backend `ROCM_ATTN`.

MLA uses `concat_and_cache_mla` instead (see section 9).

### 5. The KV cache tensor: one tensor per layer, K and V packed

At this commit the KV cache shape is not chosen by a `get_kv_cache_shape()` method.
It comes from `AttentionSpec` (`vllm/v1/kv_cache_interface.py`) and a **layout** enum `KVCacheLayout` (`vllm/v1/kv_cache_layout.py`).

- The logical shape of all layers in one buffer is `[L, B, H, N, C]`.
  L = layer, B = block, H = head slot, N = token slot in block, C = content bytes.
- Each layer gets a 4D view `[B, H, N, C]` from `create_kv_cache_views()`.
- For normal attention, `C = (head_size + head_size_v) * dtype_size` (`AttentionSpec.state_content_size_bytes`). So **K and V of one token and one head sit next to each other** in the last dimension.
- The layout enum value is a stride order. `LBNHC` (default first choice, the old "NHD") stores `[B, N, H, C]` in memory. `LBHNC` (old "HND") stores `[B, H, N, C]`.

The engine core picks one layout for the whole model in `resolve_kv_cache_layout()` (`vllm/v1/attention/backends/utils.py`).
Each backend can declare `supported_kv_cache_layouts()`; the result must be in every backend's set.
`VLLM_KV_CACHE_LAYOUT` can force a layout.

How backends read the 4D view:

| Backend | How it views the layer cache |
|---|---|
| `FLASH_ATTN` | `kv_cache` is `[B, H, N, 2*D]`; `kv_cache.transpose(1, 2).split(head_size, -1)` gives `key_cache`, `value_cache` each `[B, N, H, D]` (strided views, no copy) |
| `TRITON_ATTN` | Same split as FlashAttention; per-token-head quant modes use `_pth_key_value_caches()` |
| `FLASHINFER` | `kv_cache.permute(*layout.layer_view_order)` gives NHD or HND pages; on SM100 it declares only `LBHNC`/`BLHNC` (head-major) for the trtllm-gen kernels; NVFP4 uses `NVFP4AttentionSpec` with `2 * num_kv_heads` head slots |
| MLA backends | `num_kv_heads=1`; C = `head_size` bytes (e.g. 576 = 512 latent + 64 RoPE for DeepSeek V3); no V part (`MLAAttentionSpec.head_size_v = 0`); special byte formats like `fp8_ds_mla` set `state_content_bytes` |
| `ROCM_ATTN` | Declares `LHBNC`/`LBHNC`; `PagedAttention.split_kv_cache()` views K as `[B, H, D/x, N, x]` and V as `[B, H, D, N]` |

**Kernel block size vs manager block size.**
The KV cache manager allocates blocks of `cache_config.block_size` tokens (default `CacheConfig.DEFAULT_BLOCK_SIZE = 64`).
A kernel may need another size (for example `CUTLASS_MLA` needs 128, `FLASHMLA` needs 64, FlashAttention needs a multiple of 16).
`prepare_kernel_block_sizes()` picks one kernel block size per KV cache group.
`AttentionGroup.map_to_kernel_block_table()` (`vllm/v1/worker/utils.py`) splits each manager block into several kernel blocks in the block table.

### 6. Choosing a backend: `get_attn_backend()`

File: `vllm/v1/attention/selector.py`.

1. Build an `AttentionSelectorConfig` (a `NamedTuple`). It holds: `head_size`, `dtype`, `kv_cache_dtype`, `block_size` (only if the user set `--block-size`), `use_mla`, `has_sink`, `use_sparse`, `use_mm_prefix`, `use_per_head_quant_scales`, `attn_type`, `has_sliding_window`, `use_non_causal`, `use_batch_invariant` (`VLLM_BATCH_INVARIANT`), `use_kv_connector`, `use_pcp`, `use_dcp`, `use_adaptive_verification`, `use_rswa`, `use_hisparse`.
2. Read the user override: `attention_config.backend`. If `attention_config.backend_per_kind` has an entry for this layer's kind (from `get_attn_spec_kind()`: `full_attention`, `sliding_window`, `mla_attention`, ...), that entry wins.
3. Call the cached `_cached_get_attn_backend()`, which calls `current_platform.get_attn_backend_cls(backend, attn_selector_config, num_heads)`.
4. Import the class from the returned path with `resolve_obj_by_qualname()`.

On CUDA, `CudaPlatform.get_attn_backend_cls()` in `vllm/platforms/cuda.py` does this:

- **User picked a backend:** call `backend_class.validate_configuration(...)`. If it returns reasons, raise `ValueError("Selected backend ... is not valid ... Reason: [...]")`. There is no silent fallback.
- **No user choice:** get the priority list from `_get_backend_priorities()`. Validate every backend in order. Pick the valid one with the best (lowest) priority. If none is valid, raise and list all reasons. If `--block-size` blocked a better backend, log a warning.

`AttentionBackend.validate_configuration()` (`vllm/v1/attention/backend.py`) checks, one by one: head size, dtype, KV cache dtype, block size, multimodal prefix, MLA vs non-MLA, sinks, sparse vs dense, per-head scales, compute capability, attention type, sliding window, R-SWA, non-causal, batch invariance, KV connector, HiSparse, PCP, DCP, query-length mismatch, and finally `supports_combination()`.
Each failed check adds a string such as `"head_size not supported"`.

The CUDA priority lists (from `_get_backend_priorities()`):

| Case | Priority order |
|---|---|
| Standard, SM 10.x (Blackwell), causal | `TRITON_FLASHINFER` (only with mm-prefix), `FLASHINFER`, `FLASH_ATTN`, `TRITON_ATTN`, `FLEX_ATTENTION`, `TURBOQUANT` |
| Standard, other GPUs or non-causal | `TRITON_FLASH_ATTN` (only SM 9.x with mm-prefix), `FLASH_ATTN`, `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION`, `TURBOQUANT` |
| MLA, SM 10.x | `FLASHINFER_MLA`, `TOKENSPEED_MLA`, `CUTLASS_MLA`, `FLASH_ATTN_MLA`, `FLASHMLA`, `TRITON_MLA`, then sparse backends (FP8 KV prefers `FLASHINFER_MLA_SPARSE`; BF16 with ≤16 heads prefers `FLASH_ATTN_MLA_SPARSE_FA4`; else `FLASHMLA_SPARSE`) |
| MLA, SM 12.x | `TRITON_MLA`, `FLASHINFER_MLA_SPARSE_SM120` |
| MLA, other (e.g. Hopper) | `FLASH_ATTN_MLA`, `FLASHMLA`, `FLASHINFER_MLA`, `TRITON_MLA`, then `FLASH_ATTN_MLA_SPARSE`, `FLASHMLA_SPARSE`, `FLASHINFER_MLA_SPARSE_SM90` (first if head size is 512) |

Dense and sparse MLA backends share one list.
The check `use_sparse != cls.is_sparse()` removes the wrong kind.
ROCm, XPU and CPU have their own `get_attn_backend_cls()` in `vllm/platforms/rocm.py`, `xpu.py` and `cpu.py`.

The **registry** (`vllm/v1/attention/backends/registry.py`) maps names to class paths.
`AttentionBackendEnum.FLASH_ATTN` has the value `"vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"`.
`get_class()` imports lazily, so a missing optional library only fails when that backend is tried.
`register_backend()` lets plugins override a member or add a `CUSTOM` backend.

### 7. Metadata: `CommonAttentionMetadata` and the builders

The GPU model runner builds attention metadata once per step, before the forward pass.
Path: `vllm/v1/worker/gpu/attn_utils.py` → `build_attn_metadata()`.

1. For each KV cache group `i`, it builds one `CommonAttentionMetadata` with the shared tensors and that group's `block_table` and `slot_mapping`.
2. For each `AttentionGroup` (layers in the group that share backend, spec, and query head count), it calls `attn_group.build_metadata(common_attn_metadata)`.
3. `AttentionGroup.build_metadata()` (`vllm/v1/worker/utils.py`) translates the block table to kernel blocks, then calls `builder.build(common_prefix_len=0, common_attn_metadata)`.
4. The result goes into a dict `{layer_name: metadata}`. This dict is the `attn_metadata` in the `ForwardContext`.

Builders are created at startup in `init_attn_backend()` (same file).
It groups layers, picks kernel block sizes, creates builders with `backend.get_builder_cls()`, shares one workspace buffer, and computes the weakest CUDA graph support with `get_attn_cg_support()`.

**Batch order.**
Before metadata is built, the runner sorts requests with `sort_batch_req_ids()` (`vllm/v1/worker/gpu/model_runner.py`).
The order is: spec-verify / decode requests first, then short extends, then prefills.
So tokens `[0, num_decode_tokens)` are decodes and the rest are prefills.
`split_decodes_and_prefills()` (`vllm/v1/attention/backends/utils.py`) relies on this.
It takes a `decode_threshold` (the builder's `reorder_batch_threshold`) and returns `(num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens)`.

The meaning of the main fields (diagram from the comment in `FlashAttentionMetadata`):

```
|---------- context_len (already in cache) ----|-- query_len (new) --|
|------------------------ seq_len ------------------------------------|
```

- `query_start_loc`: prefix sum of `query_len`, shape `[num_reqs + 1]`. Request `r` owns query tokens `query_start_loc[r] : query_start_loc[r+1]`.
- `seq_lens`: total tokens per request **including** the new ones, shape `[num_reqs]`.
- `block_table_tensor`: `[num_reqs, max_blocks]` of block numbers.
- `max_query_len`, `max_seq_len`: upper bounds the kernels use for grid size.
- `slot_mapping`: per-token write slots (section 4).
- `causal`: `True`, `False`, or a per-request int32 tensor.

### 8. Mixed prefill + decode in one kernel call

The key trick is **variable-length ("varlen") attention**.
All tokens of all requests sit in one flat query tensor.
`cu_seqlens_q = query_start_loc` tells the kernel where each request starts.
`seqused_k = seq_lens` tells it how many cached tokens each request has.
The causal mask is aligned to the end: query token `i` of a request at absolute position `context_len + i` may see keys `0 .. context_len + i`.
A decode request is just a request with `query_len = 1`.
A prefill chunk is a request with a large `query_len` and maybe some context.
So one call handles both.

`FLASH_ATTN` does exactly one call per layer.
In `FlashAttentionImpl.forward()` (non-DCP path):

```python
_FA4_DENSE_ATTENTION_KERNEL(
    q=query[:num_actual_tokens], k=key_cache, v=value_cache,
    out=output[:num_actual_tokens],
    cu_seqlens_q=attn_metadata.query_start_loc,
    max_seqlen_q=attn_metadata.max_query_len,
    seqused_k=attn_metadata.seq_lens,
    max_seqlen_k=attn_metadata.max_seq_len,
    block_table=attn_metadata.block_table,
    causal=causal, window_size=sliding_window_size,
    scheduler_metadata=attn_metadata.scheduler_metadata,
    fa_version=self.vllm_flash_attn_version, num_splits=attn_metadata.max_num_splits, ...)
```

`_FA4_DENSE_ATTENTION_KERNEL` is an instance of `FA4DenseAttentionKernel` (a JIT-warmable wrapper in the same file).
It ends in `flash_attn_varlen_func()` from `vllm/vllm_flash_attn/flash_attn_interface.py`.
That function dispatches to `torch.ops._vllm_fa2_C.varlen_fwd` (FA2), `torch.ops._vllm_fa3_C.fwd` (FA3), or the CuTe-DSL FA4 interface.
For FA3, `FlashAttentionMetadataBuilder.build()` can pre-compute an **AOT schedule** with `get_scheduler_metadata()`.

`TRITON_ATTN` also does one call: `unified_attention()` in `vllm/v1/attention/ops/triton_unified_attention.py`.
Each Triton program handles one block of query rows (`BLOCK_Q`) of one request and one KV head.
It finds its request by a binary search over `query_start_loc` (`find_seq_idx()` in `triton_attention_helpers.py`).
It then loops over KV tiles, loading K/V through the block table, with online softmax.
If the batch is decode-heavy and small, it uses a **3D split-K** grid: several programs share one sequence's KV, write partial results to `softmax_segm_output/max/expsum`, and `reduce_segments` merges them.

`FLASHINFER` and MLA backends instead **split** the batch.
They run decode tokens `[:num_decode_tokens]` with a decode kernel and prefill tokens `[num_decode_tokens:]` with a prefill kernel, both in the same `forward()`.

### 9. MLA: Multi-head Latent Attention (DeepSeek-style)

MLA compresses K and V into one small latent vector per token.
Files: `vllm/model_executor/layers/mla.py` and `vllm/model_executor/layers/attention/mla_attention.py`.

`MultiHeadLatentAttentionWrapper.forward(positions, hidden_states)`:

1. Projects hidden states to `q_c` (query latent) and `kv_lora`, then splits `kv_lora` into `kv_c` (latent, size `kv_lora_rank`) and `k_pe` (RoPE part, size `qk_rope_head_dim`).
2. Normalizes `kv_c` with `kv_a_layernorm`, computes `q` with `q_b_proj`, applies RoPE to the RoPE parts of `q` and `k_pe`.
3. For sparse MLA, runs the `indexer` (writes top-k token indices).
4. Calls `self.mla_attn(q, kv_c_normed, k_pe, output_shape=...)` (an `MLAAttention`).
5. Applies `o_proj`.

`MLAAttention.forward()` mirrors `Attention.forward()`.
The cache write is `torch.ops.vllm.unified_mla_kv_cache_update`, which ends in `MLAAttentionImpl.do_kv_cache_update()` → `ops.concat_and_cache_mla(kv_c_normed, k_pe, kv_cache, slot_mapping, ...)`.
The CUDA kernel `concat_and_cache_mla_kernel` in `csrc/cache_kernels.cu` writes `[kv_c | k_pe]` (e.g. 512 + 64 = 576 values) into one cache row per token.
Attention is `torch.ops.vllm.unified_mla_attention_with_output` → `MLAAttention.forward_impl()`.

`forward_impl()` splits the batch:

- **Decode tokens (first `num_decode_tokens`)** use `impl.forward_mqa()`. This is the "data-movement friendly" form. The query is first multiplied by `W_UK` (absorbed), so attention runs directly on the latent cache as MQA (one KV head). The output is then multiplied by `W_UV` in `_v_up_proj()`.
- **Prefill tokens (the rest)** use `impl.forward_mha()`. This is the "compute friendly" form. Latent K/V is expanded to full heads with `kv_b_proj`, and a normal MHA prefill kernel runs. Long cached context is processed in workspace-sized chunks; chunk results are merged with `merge_attn_states()` using their LSE.

The decode kernel is the backend (`FLASHMLA`, `FLASHINFER_MLA`, `CUTLASS_MLA`, `TRITON_MLA`, `FLASH_ATTN_MLA`, ...).
The prefill kernel is chosen separately by `get_mla_prefill_backend()` in `vllm/v1/attention/backends/mla/prefill/selector.py` (FlashAttention, FlashInfer, TRT-LLM Ragged, TokenSpeed, or AITER on ROCm).
`--attention-config.mla_prefill_backend` overrides it.

`MLACommonMetadataBuilder.reorder_batch_threshold` defaults to 1.
`FlashAttnMLAMetadataBuilder` sets it to 512, so small prefills go through the decode (MQA) path.
`query_len_support` (`SINGLE_ONLY`, `UNIFORM`, `VARLEN`) tells whether spec-decode queries can use the decode kernel.

**Sparse MLA** (DeepSeek V3.2 / V4 style) adds an indexer.
`SparseAttnIndexer` (`vllm/model_executor/layers/sparse_attn_indexer.py`) is a `CustomOp`.
Its function `sparse_attn_indexer()` writes quantized index keys to a side cache, computes MQA logits between the index query and the cached index keys (`mqa_logits` / `paged_mqa_logits`), and selects the top-k tokens into `topk_indices_buffer`.
The sparse MLA backend then attends only to those top-k tokens.
`SparseMQAIndexer` (`sparse_mqa_indexer.py`) is the DeepSeek V4.1 variant: it scores only "candidate blocks" from an earlier indexer, with DeepGEMM sparse MQA-logits kernels, so the work is proportional to candidates, not the whole context.
The CUDA top-k kernels are in `csrc/attention/dsa/`.

### 10. FlashAttention vs FlashInfer vs Triton vs MLA

| Aspect | `FLASH_ATTN` | `FLASHINFER` | `TRITON_ATTN` | MLA backends |
|---|---|---|---|---|
| Kernel source | vLLM fork of FlashAttention (`vllm/vllm_flash_attn`, `_vllm_fa2_C`, `_vllm_fa3_C`, CuTe FA4) | `flashinfer` library: native wrappers or TRT-LLM kernels (XQA on SM90/SM120, trtllm-gen on SM100) | Pure Triton in `vllm/v1/attention/ops/` | FlashMLA, FlashInfer MLA, CUTLASS, Triton, FA-MLA, TokenSpeed |
| Mixed batch | One varlen call | Separate decode and prefill calls | One varlen call (2D or 3D grid) | `forward_mqa` for decodes, `forward_mha` for prefills |
| Per-step planning | Optional FA3 AOT `scheduler_metadata` | `plan()` on wrappers in `build()` | Split-K buffers in metadata | Chunked-context plan for prefill |
| Kernel block sizes | `MultipleOf(16)` (64 for SM90 FA4 FP8, head 512) | `[16, 32, 64]`; up to 1024 on SM100 GQA with trtllm-gen | `MultipleOf(16)` | FlashMLA 64, FlashInfer-MLA 32/64, CUTLASS 128, Triton multiple of 16 |
| FP8 KV | Yes (`fp8`, `fp8_e4m3`) | Yes, also `fp8_e5m2`, `nvfp4` | Yes, and per-token-head modes | Backend-dependent (`fp8_ds_mla`, ...) |
| Version choice | `get_flash_attn_version()`: FA3 on SM9.x, FA4 on SM10.x, else FA2; `flash_attn_version` config overrides | `use_trtllm_attention` config | n/a | n/a |
| Main platform use | Default on non-Blackwell NVIDIA | Default on Blackwell (causal) | Fallback; portable; also AMD | DeepSeek-style models |

### 11. All standard backends (grouped)

| Group | Enum name(s) | File | Notes |
|---|---|---|---|
| NVIDIA main | `FLASH_ATTN`, `FLASHINFER`, `CAKE`, `TRITON_ATTN`, `FLEX_ATTENTION` | `flash_attn.py`, `flashinfer.py`, `triton_attn.py`, `flex_attention.py` | General decoder attention; `CAKE` is FlashInfer on Cake FMHA kernels |
| Different K/V head sizes | `FLASH_ATTN_DIFFKV`, `TRITON_ATTN_DIFFKV` | `flash_attn_diffkv.py`, `triton_attn_diffkv.py` | `head_size_v != head_size` |
| Composites | `TRITON_FLASH_ATTN`, `TRITON_FLASHINFER` | `triton_flash_attn.py`, `triton_flashinfer.py`, `composite.py` | Triton for bidirectional image prefixes, FA/FlashInfer for causal text |
| Special NVIDIA | `B12X` (SM12x), `HPC_ATTN` (Hopper, Hy3), `FLASHINFER_TS` | `b12x.py`, `hpc_attn.py`, `flashinfer_ts.py` | Narrow hardware or model support |
| Quantized KV | `TURBOQUANT`, `ULTRAQUANT` | `turboquant_attn.py`, `ultraquant_attn.py` | Packed low-bit KV cache formats |
| AMD ROCm | `ROCM_ATTN`, `ROCM_AITER_FA`, `ROCM_AITER_FA_GLUON`, `ROCM_AITER_UNIFIED_ATTN`, `ROCM_SEGMENTED_ATTN`, `ROCM_RDNA_ATTN`, `ROCM_OCTAVE` | `rocm_*.py` | AITER, HIP and Triton kernels |
| Intel / CPU | `XPU_ATTN`, `CPU_ATTN` | `xpu_attn.py`, `cpu_attn.py` | `zentorch_sdpa.py` is encoder-only on Zen CPUs |
| MLA dense | `FLASHMLA`, `FLASHINFER_MLA`, `CUTLASS_MLA`, `TRITON_MLA`, `FLASH_ATTN_MLA`, `TOKENSPEED_MLA`, `ROCM_AITER_MLA`, `ROCM_AITER_TRITON_MLA`, `CPU_MLA`, `AMX_MLA` | `mla/*.py` | Decode kernels for MLA |
| MLA sparse | `FLASHMLA_SPARSE`, `FLASHINFER_MLA_SPARSE`, `FLASHINFER_MLA_SPARSE_SM120`, `FLASHINFER_MLA_SPARSE_SM90`, `FLASH_ATTN_MLA_SPARSE`, `FLASH_ATTN_MLA_SPARSE_FA4`, `ROCM_AITER_MLA_SPARSE`, `XPU_MLA_SPARSE` | `mla/*sparse*.py` | Attend to top-k tokens only |
| Model-owned | `*_DSV4`, `*_DSV41`, `MINIMAX_M3_SPARSE`, `CUTLASS_MSA`, `TRITON_MSA`, `STEP5_DSA`, `NEMOTRON_SHORTCUT_SDSA`, `KIMI_K3_KV_BALANCED_MLA` | under `vllm/models/...` | Class paths live in model folders |

### 12. CUDA graph support levels

`AttentionCGSupport` in `vllm/v1/attention/backend.py` has four levels:

- `ALWAYS` (3): full CUDA graphs work for any batch, also mixed prefill + decode.
- `UNIFORM_BATCH` (2): full graphs work when every request has the same query length (decode, or spec-decode with `1 + k` tokens).
- `UNIFORM_SINGLE_TOKEN_DECODE` (1): full graphs only for pure single-token decode.
- `NEVER` (0): no full graphs; only piecewise graphs (attention stays eager).

Each builder reports its level with `get_cudagraph_support(vllm_config, kv_cache_spec)`.
`get_attn_cg_support()` takes the weakest level over all groups.
`CompilationConfig.resolve_cudagraph_mode_and_sizes()` then downgrades the mode: for example `FULL` becomes `FULL_AND_PIECEWISE` if support is not `ALWAYS`, and full decode graphs with spec decode need at least `UNIFORM_BATCH`.

| Builder | Level |
|---|---|
| `FlashAttentionMetadataBuilder` | `ALWAYS` with FA3/FA4 or on XPU; `UNIFORM_BATCH` with FA2 |
| `TritonAttentionMetadataBuilder` | `ALWAYS` |
| `FlexAttention` builder | `ALWAYS` |
| `FlashInferMetadataBuilder` | Dynamic: `UNIFORM_BATCH` when TRT-LLM decode is usable; `UNIFORM_SINGLE_TOKEN_DECODE` otherwise and with DCP |
| `FlashInferMLA` builder | `ALWAYS` |
| `FlashMLA`, `TritonMLA`, `FlashAttnMLA`, `TokenspeedMLA`, sparse MLA builders | `UNIFORM_BATCH` |
| `CutlassMLA` builder | `UNIFORM_SINGLE_TOKEN_DECODE` |
| `ROCM_ATTN` builder | `ALWAYS` |
| `ROCM_AITER_FA`, `B12X`, `TURBOQUANT`, `XPU_ATTN`, `ROCM_RDNA_ATTN`, `ROCM_OCTAVE` | `UNIFORM_BATCH` |
| Composite (mm-prefix routing) | `UNIFORM_SINGLE_TOKEN_DECODE`, or `NEVER` with unclamped sliding windows |
| Base class default | `NEVER` |

FlashAttention's metadata uses `max_num_splits` only when the batch fits a full CUDA graph (`attention_config.flash_attn_max_num_splits_for_cuda_graph`, default 32).
Outside graphs it passes 0, which lets FA3 choose its own split heuristic.

### 13. Special layers

- `CrossAttention`: decoder queries, encoder K/V. It builds its own slot mapping for encoder tokens (`_get_cross_slot_mapping()`).
- `EncoderOnlyAttention`: wraps the backend so metadata is non-causal and keeps no cache.
- `PrefillPrefixLMAttention`: reuses the encoder-only wrapper (always `causal=False`) but keeps `attn_type=DECODER`, so a KV cache exists.
- `ChunkedLocalAttention`: wraps the backend with `make_local_attention_virtual_batches()` so each chunk is its own virtual request.
- `RSWAAttention`: only overrides `get_kv_cache_config()` to use `RSWAManager`; masking lives in FA4 `mask_mod` or FlexAttention.
- `StaticSinkAttention`: keeps fixed sink tokens.
- `MMEncoderAttention`: cache-free attention for vision encoders; selects FA, FlashInfer, Triton or SDPA directly.
- KV sharing: a layer with `kv_sharing_target_layer_name` skips the cache write and reads the target layer's cache.

## Key data structures

**`AttentionBackend`** (`vllm/v1/attention/backend.py`, class methods only, no state)

| Member | Meaning |
|---|---|
| `get_name()` | Enum name, e.g. `"FLASH_ATTN"` |
| `get_impl_cls()`, `get_builder_cls()` | The `AttentionImpl` and `AttentionMetadataBuilder` classes |
| `supported_dtypes`, `supported_kv_cache_dtypes` | Allowed model and cache dtypes |
| `get_supported_kernel_block_sizes()` | List of ints or `MultipleOf(n)` |
| `forward_includes_kv_cache_update` | If `False`, the layer calls `do_kv_cache_update()` first |
| `supports_head_size()`, `supports_sink()`, `is_mla()`, `is_sparse()`, `supports_compute_capability()`, ... | Feature checks used by `validate_configuration()` |
| `supported_kv_cache_layouts()` | Layouts the kernels accept, or `None` |
| `customize_spec()` | Change the `AttentionSpec` (e.g. NVFP4 packing) |

**`AttentionImpl`** (instance per layer)

| Member | Meaning |
|---|---|
| `__init__(num_heads, head_size, scale, num_kv_heads, alibi_slopes, sliding_window, kv_cache_dtype, logits_soft_cap, attn_type, kv_sharing_target_layer_name, ...)` | Fixed layer parameters |
| `forward(layer, query, key, value, kv_cache, attn_metadata, output, ...)` | Runs attention into `output` |
| `do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)` | Writes K/V (backends with `forward_includes_kv_cache_update=False`) |
| `supports_quant_query_input`, `can_return_lse_for_decode`, `supports_dcp`, `supports_pcp` | Capability flags |

**`MLAAttentionImpl`** adds `forward_mha()`, `forward_mqa()`, and its own `do_kv_cache_update()` (calls `concat_and_cache_mla`).

**`CommonAttentionMetadata`** (dataclass, one per KV cache group per step)

| Field | Shape / type | Meaning |
|---|---|---|
| `query_start_loc`, `query_start_loc_cpu` | `[num_reqs+1]` | Start of each request in the flat token tensor |
| `seq_lens` | `[num_reqs]` | Context + new tokens per request |
| `seq_lens_cpu_upper_bound` | `[num_reqs]` or None | CPU upper bound (avoids GPU→CPU sync) |
| `num_reqs`, `num_actual_tokens` | int | Batch sizes (tokens may include padding) |
| `max_query_len`, `max_seq_len` | int | Upper bounds for kernels |
| `block_table_tensor` | `[num_reqs, max_blocks]` | Block numbers per request |
| `slot_mapping` | `[num_tokens]` int64 | Write slot per token, `-1` for padding |
| `causal` | bool or tensor | Causal mask flag |
| `positions`, `is_prefilling`, `mm_req_doc_ranges`, `dcp_local_seq_lens`, ... | optional | Extra inputs for special features |

**`FlashAttentionMetadata`**

| Field | Meaning |
|---|---|
| `num_actual_tokens`, `max_query_len`, `max_seq_len` | Sizes |
| `query_start_loc`, `seq_lens`, `block_table`, `slot_mapping` | Copied from common metadata |
| `scheduler_metadata`, `max_num_splits` | FA3 AOT schedule and split count |
| `causal`, `mm_prefix_query_range_tensor`, `rswa_*`, `dcp_*` | Masking and context-parallel extras |

**`FlashInferMetadata`**

| Field | Meaning |
|---|---|
| `kv_cache_layout` | Resolved `KVCacheLayout` |
| `num_decodes`, `num_decode_tokens`, `num_prefills`, `num_prefill_tokens` | Split of the batch |
| `prefill` | `FIPrefill` (native wrapper) or `TRTLLMPrefill` (block tables, seq lens, cumulative lens) |
| `decode` | `FIDecode` (native wrapper) or `FlashInferTrtllmAPIDecode` (kernel `XQA` or `TRTLLM_GEN`) |
| `q_data_type_prefill`, `q_data_type_decode` | Query dtypes (can differ on SM90) |

**`MLACommonMetadata`**

| Field | Meaning |
|---|---|
| `num_decodes`, `num_decode_tokens`, `num_prefills` | Split of the batch |
| `prefill: MLACommonPrefillMetadata` | Block table, query offsets, `chunked_context` (workspace chunks), prefill backend |
| `decode: MLACommonDecodeMetadata` | `block_table`, `seq_lens` for decode requests |
| `shardq` | Token-sharded prefill info (sparse MLA under TP) |

**`AttentionSpec`** (`vllm/v1/kv_cache_interface.py`)

| Field | Meaning |
|---|---|
| `block_size` | Tokens per manager block |
| `num_kv_heads`, `head_size`, `head_size_v`, `dtype` | Geometry of K/V |
| `kv_quant_mode` | None, FP8 per tensor, per-token-head, NVFP4, ... |
| `num_head_slots`, `state_content_bytes` | Override H and C for packed formats |
| `state_content_size_bytes` (property) | `(head_size + head_size_v) * dtype_size` by default |

## Pseudocode

**A. The layer forward (simplified from `Attention.forward()` and the two custom ops).**

```python
# Simplified. Real code: vllm/model_executor/layers/attention/attention.py
def attention_forward(layer, q, k, v):
    ctx = get_forward_context()
    meta = ctx.attn_metadata[layer.layer_name]
    slots = ctx.slot_mapping[layer.layer_name]
    kv_cache = layer.kv_cache                      # [B, H, N, 2*D] view

    q = q.view(-1, layer.num_heads, layer.head_size)
    k = k.view(-1, layer.num_kv_heads, layer.head_size)
    v = v.view(-1, layer.num_kv_heads, layer.head_size_v)
    out = torch.empty(q.shape[0], layer.num_heads, layer.head_size_v)

    # 1) write new K/V into their slots
    if not layer.attn_backend.forward_includes_kv_cache_update \
            and layer.kv_sharing_target_layer_name is None:
        layer.impl.do_kv_cache_update(layer, k, v, kv_cache, slots)

    # 2) attention over cache (+ KV connector hooks if enabled)
    layer.impl.forward(layer, q, k, v, kv_cache, meta, output=out)
    return out.view(q.shape[0], -1)
```

**B. Slot mapping and cache write (simplified from `_compute_slot_mappings_kernel` and `reshape_and_cache_flash_kernel`).**

```python
# Simplified. Real code: vllm/v1/worker/gpu/block_table.py, csrc/cache_kernels.cu
def compute_slot_mapping(positions, req_of_token, block_table, block_size):
    blk_idx = positions // block_size
    blk_num = block_table[req_of_token, blk_idx]
    return blk_num * block_size + positions % block_size   # -1 for padding

def reshape_and_cache_flash(key, value, kv_cache, slot_mapping, head_size):
    # kv_cache: [B, H, N, 2*D]  ->  K, V views: [B, N, H, D]
    k_cache, v_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    for t in range(slot_mapping.numel()):       # one CUDA block per token
        s = int(slot_mapping[t])
        if s < 0:
            continue                             # padded token
        b, off = divmod(s, k_cache.shape[1])     # block, offset in block
        k_cache[b, off] = key[t]                 # all heads of token t
        v_cache[b, off] = value[t]               # (scaled to FP8 if needed)
```

**C. Paged attention for one varlen batch (what FA / Triton kernels compute).**

```python
# Simplified math. One loop per request; real kernels tile and run in parallel.
def paged_attention(q, k_cache, v_cache, query_start_loc, seq_lens,
                    block_table, scale, block_size, causal=True):
    # q: [T, Hq, D]; k_cache, v_cache: [B, N, Hkv, D]
    out = torch.empty_like(q)
    group = q.shape[1] // k_cache.shape[2]           # GQA: q heads per kv head
    for r in range(len(seq_lens)):
        qs, qe = query_start_loc[r], query_start_loc[r + 1]
        L = int(seq_lens[r])                         # context + new tokens
        n_blk = (L + block_size - 1) // block_size
        blocks = block_table[r, :n_blk]
        K = k_cache[blocks].reshape(-1, *k_cache.shape[2:])[:L]   # gather
        V = v_cache[blocks].reshape(-1, *v_cache.shape[2:])[:L]
        K = K.repeat_interleave(group, dim=1)        # [L, Hq, D]
        V = V.repeat_interleave(group, dim=1)
        Q = q[qs:qe]                                 # [Lq, Hq, D]
        s = torch.einsum("qhd,khd->hqk", Q, K) * scale
        if causal:                                   # end-aligned mask
            ctx = L - (qe - qs)
            qpos = ctx + torch.arange(qe - qs)[:, None]
            s = s.masked_fill(torch.arange(L)[None, :] > qpos, float("-inf"))
        p = s.softmax(dim=-1)
        out[qs:qe] = torch.einsum("hqk,khd->qhd", p, V)
    return out
```

A decode request has `qe - qs == 1`, so its mask allows all `L` keys.
A prefill chunk has many query rows and sees its own past plus the cached context.

**D. Split-K merge (what `reduce_segments` and `merge_attn_states` do).**

```python
# Simplified. Combine partial results o1, o2 with their log-sum-exp lse1, lse2.
def merge(o1, lse1, o2, lse2):
    m = torch.maximum(lse1, lse2)
    w1, w2 = torch.exp(lse1 - m), torch.exp(lse2 - m)
    return (o1 * w1[..., None] + o2 * w2[..., None]) / (w1 + w2)[..., None]
```

**E. Backend selection (simplified from `CudaPlatform.get_attn_backend_cls()`).**

```python
# Simplified. Real code: vllm/platforms/cuda.py, vllm/v1/attention/selector.py
def select_backend(cfg, user_choice):
    if user_choice is not None:
        reasons = user_choice.get_class().validate_configuration(**cfg)
        if reasons:
            raise ValueError(f"Selected backend {user_choice} is not valid: {reasons}")
        return user_choice
    for prio, name in enumerate(get_backend_priorities(cfg)):
        try:
            if not name.get_class().validate_configuration(**cfg):
                return name                     # first valid = best priority
        except ImportError:
            continue
    raise ValueError("No valid attention backend found")
```

**F. MLA decode in latent space (simplified from the notes at the top of `mla_attention.py`).**

```python
# Simplified. N heads, P nope dim, R rope dim, Lkv latent dim, V value dim.
def mla_decode(q_nope, q_pe, latent_cache, W_UK, W_UV):
    # q_nope [S, N, P], q_pe [S, N, R]; latent_cache rows = [kv_c | k_pe], [C, Lkv+R]
    ql_nope = torch.einsum("snp,lnp->snl", q_nope, W_UK)   # absorb W_UK
    q_mqa = torch.cat([ql_nope, q_pe], dim=-1)              # [S, N, Lkv+R]
    k = latent_cache                                        # one shared "KV head"
    v = latent_cache[:, :W_UK.shape[0]]                     # kv_c part only
    o_latent = sdpa(q_mqa, k[:, None], v[:, None])          # MQA -> [S, N, Lkv]
    return torch.einsum("snl,lnv->snv", o_latent, W_UV)     # up-project to V
```

## Knobs

| Knob | Where read | Effect |
|---|---|---|
| `--attention-backend NAME` | `vllm/engine/arg_utils.py` (`attention_backend`), copied into `AttentionConfig.backend` | Force one backend; invalid choice raises |
| `--attention-config` / `-ac` (e.g. `-ac.backend FLASH_ATTN`) | `vllm/config/attention.py` → `AttentionConfig` | Structured attention config; mutually exclusive with `--attention-backend` for the backend field |
| `AttentionConfig.backend_per_kind` | `selector.get_attn_backend()` | Backend per KV group kind (`full_attention`, `sliding_window`, `mla_attention`, ...) |
| `AttentionConfig.flash_attn_version` (2/3/4) | `fa_utils.get_flash_attn_version()` | Force FlashAttention version |
| `AttentionConfig.flash_attn_max_num_splits_for_cuda_graph` (32) | `FlashAttentionMetadataBuilder` | Split count inside full CUDA graphs |
| `AttentionConfig.use_trtllm_attention` | FlashInfer backend | Use or avoid TRT-LLM (XQA / trtllm-gen) kernels |
| `AttentionConfig.flashinfer_paged_backend` (`trtllm-gen`/`cake`) | FlashInfer backend | Set to `cake` by `--attention-backend CAKE` |
| `AttentionConfig.disable_flashinfer_q_quantization` | FlashInfer backend | Do not quantize Q to FP8 with FP8 KV |
| `AttentionConfig.mla_prefill_backend` | `mla/prefill/selector.py` | Force the MLA prefill kernel |
| `AttentionConfig.use_non_causal` | selector, CUDA priority list | Non-causal decoder attention (changes Blackwell priority) |
| `AttentionConfig.use_prefill_query_quantization` | ROCm AITER FA, MLA | Quantize Q in prefill |
| `AttentionConfig.indexer_*`, `sparse_mla_*`, `hisparse_config` | sparse indexer and sparse MLA | Sparse attention tuning |
| `AttentionConfig.flex_attn_block_m/_n` | `Attention.__init__` for `FLEX_ATTENTION` | FlexAttention tile sizes |
| `--kv-cache-dtype` (`CacheConfig.cache_dtype`) | `Attention.__init__`, selector | `auto`, `fp8`, `fp8_e4m3`, `fp8_e5m2`, `nvfp4`, ... |
| `--kv-cache-dtype-skip-layers` | `Attention.__init__` | Keep some layers unquantized |
| `--block-size` (`CacheConfig.block_size`, default 64) | selector (only if user set), KV cache manager | Manager block size; can exclude backends |
| `VLLM_KV_CACHE_LAYOUT` | `vllm/envs.py`, `resolve_kv_cache_layout()` | Force `LBNHC`, `LBHNC`, `LHBNC`, `BLHNC`, `BLNHC`, `BHLNC` (or legacy `NHD`/`HND`) |
| `VLLM_BATCH_INVARIANT` | selector, builders | Batch-invariant mode; some backends refuse it |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `vllm/compilation/breakable_cudagraph.py` | Breakable graph capture around attention |
| `VLLM_MLA_DISABLE` | `vllm/config/model.py`, `vllm/transformers_utils/model_arch_config_convertor.py` | Turn off MLA for MLA models (model config then reports no MLA) |
| `--decode-context-parallel-size`, `prefill_context_parallel_size` | selector (`use_dcp`, `use_pcp`), builders | Context parallel attention |

## How it connects

- **From the model code (section on models):** models create `Attention` / `MultiHeadLatentAttentionWrapper` in their attention blocks and call them with Q/K/V.
- **From the KV cache manager and scheduler:** `Attention.get_kv_cache_config()` and `MLAAttention.get_kv_cache_config()` give `AttentionSpec`s. The KV cache manager allocates blocks and fills the block tables. The scheduler decides how many tokens each request runs (prefill chunks, decodes, spec tokens).
- **From the GPU model runner (`vllm/v1/worker/gpu/`):** `init_attn_backend()` builds attention groups and metadata builders at startup. `bind_kv_caches()` calls `layer.bind_kv_cache()` with the per-layer view. Every step, `compute_slot_mappings()` and `build_attn_metadata()` produce `slot_mapping` and `attn_metadata`, which go into `set_forward_context()`.
- **To compilation and CUDA graphs:** `unified_attention_with_output` and `unified_mla_attention_with_output` are splitting ops for piecewise graphs. `get_attn_cg_support()` feeds `CompilationConfig.resolve_cudagraph_mode_and_sizes()`.
- **To KV transfer (disaggregated prefill):** `@maybe_transfer_kv_layer` calls the KV connector before and after each layer's attention.
- **To platforms:** `current_platform.get_attn_backend_cls()` owns priorities; `opaque_attention_op()` decides custom-op vs direct call.
- **To speculative decoding:** builders raise `reorder_batch_threshold` with `max_decode_query_len()` so verify requests use decode kernels; `update_draft_decode_metadata()` lets drafters refresh metadata inside CUDA graphs.

```mermaid
flowchart LR
    S["Scheduler output"] --> R["GPU model runner"]
    R --> SORT["sort_batch_req_ids: decodes first"]
    SORT --> SM["compute_slot_mappings"]
    SORT --> CAM["CommonAttentionMetadata per KV group"]
    CAM --> BLD["builder.build for each AttentionGroup"]
    BLD --> MD["attn_metadata dict by layer name"]
    SM --> FCX["set_forward_context"]
    MD --> FCX
    FCX --> MOD["model.forward"]
    MOD --> L["Attention.forward per layer"]
    L --> W["do_kv_cache_update via slot_mapping"]
    L --> K["impl.forward via block_table"]
    K --> D1["decode tokens: first num_decode_tokens"]
    K --> P1["prefill tokens: the rest"]
    D1 --> O["output written in place"]
    P1 --> O
```

```mermaid
flowchart TD
    A["Attention.__init__ calls get_attn_backend"] --> B["Build AttentionSelectorConfig"]
    B --> C{"backend_per_kind or backend set?"}
    C -->|"yes"| D["validate_configuration on that backend"]
    D -->|"reasons found"| E["raise ValueError"]
    D -->|"no reasons"| F["use it"]
    C -->|"no"| G["_get_backend_priorities by capability and MLA"]
    G --> H["validate each backend in order"]
    H --> I{"any valid?"}
    I -->|"yes"| J["pick lowest priority number"]
    I -->|"no"| E
    J --> F
    F --> K["impl = backend.get_impl_cls()(...)"]
```

## Not confirmed

- `AttentionBackendEnum.NO_ATTENTION` points to `vllm.v1.attention.backends.no_attention.NoAttentionBackend`, but that file does not exist at this commit (not confirmed how it is used; `grep` finds no other reference).
- FlashInfer kernel block sizes come from `_kernel_block_sizes()` in `flashinfer.py`: `[16, 32, 64]` normally, and up to 1024 only on SM100 GQA with usable trtllm-gen and head size 64/128/256. I did not check every other branch of that function (not confirmed).
- I did not trace every non-NVIDIA backend's forward path in detail (ROCm, XPU, CPU, Octave, TurboQuant, UltraQuant). Their rows in the tables come from registry names, module docstrings, and `_cudagraph_support` values only.
- The internal details of the FA4 CuTe-DSL kernel and the FlashInfer TRT-LLM kernels live in external libraries, so the "one varlen call" description for FA4 is from the call site, not from kernel source (not confirmed inside the kernel).
