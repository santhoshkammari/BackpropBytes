# 06. Attention backends

> Scope: `python/sglang/srt/layers/attention/` (60+ modules, ~66,600 lines: `base_attn_backend.py`, `attention_registry.py`, `flashattention_backend.py`, `flashinfer_backend.py`, `flashinfer_mla_backend.py`, `flashmla_backend.py`, `triton_backend.py`, `trtllm_mha_backend.py`, `trtllm_mla_backend.py`, `dsa_backend.py`, `deepseek_v4_backend.py`, `hybrid_linear_attn_backend.py`, `linear/`, `mamba/`), `python/sglang/srt/layers/radix_attention.py`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["RadixAttention.forward: q, k, v, ForwardBatch"] --> B["AttentionBackend.forward dispatches on ForwardMode"]
  B -->|"idle"| C["empty output"]
  B -->|"decode"| D["forward_decode"]
  B -->|"mixed, NPU"| E["forward_mixed"]
  B -->|"extend, verify, draft"| F["forward_extend"]
  D --> G["Backend family: FlashInfer, FlashAttention, FlashMLA, TRT-LLM, Triton, AITER, Ascend, DSA, DSV4"]
  E --> G
  F --> G
  G --> H["Kernels read req_to_token page table and KV pool"]
  I["attention_registry: name to factory"] --> J["ModelRunner picks prefill and decode backends"]
  J --> G
  K["ForwardBatch metadata: seq lens, page tables, mask"] --> G
```

The attention backend is the code that actually computes `softmax(QKᵀ)V` over the KV cache. SGLang has many of them because the best kernel depends on the GPU vendor, the model's attention type (MHA, MLA, sparse), the forward mode, and the dtype. They all implement one interface, and the model calls that interface through `RadixAttention`.

## What this part does

- **In:** query, key and value tensors from a model layer, the layer's `RadixAttention` module (head counts, scaling, dtype), and the `ForwardBatch` (sequence lengths, KV indices, page tables, attention mask metadata).
- **Out:** attention output of shape `[num_tokens, tp_q_head_num * v_head_dim]`, plus KV writes into the pool, and optionally LSE for combine/verify paths.
- **Why it exists:** a single kernel cannot serve every (hardware, model, mode) combination. The backend abstraction lets SGLang swap the kernel without touching the model code, and lets one model mix backend implementations per layer (hybrid linear attention).

## File map

| Path | One line |
| - | - |
| `base_attn_backend.py` | `AttentionBackend` ABC: metadata contract, `forward` dispatch, window and verify hooks, graph variants. |
| `attention_registry.py` | `ATTENTION_BACKENDS` name→factory registry, `register_attention_backend`, `attn_backend_wrapper` for hybrid models, per-vendor factories. |
| `flashattention_backend.py` | FlashAttention v3/v4 for MHA. |
| `flashinfer_backend.py` | FlashInfer MHA (prefill and decode kernels, page tables). |
| `flashinfer_mla_backend.py` | FlashInfer for MLA. |
| `flashmla_backend.py` | FlashMLA (Hopper MLA kernel). |
| `triton_backend.py` | Triton reference/portable implementation. |
| `trtllm_mha_backend.py`, `trtllm_mla_backend.py` | TensorRT-LLM kernels for MHA and MLA. |
| `aiter_backend.py`, `aiter_triton_mla.py`, `hip_flash_mla.py` | AMD ROCm kernels. |
| `dsa_backend.py`, `dsa/` | DeepSeek sparse attention (indexer + top-k). |
| `deepseek_v4_backend.py` and friends | DeepSeek-V4 attention variants (HIP radix, mega, TRT-LLM). |
| `qsa/`, `minimax_sparse/`, `sdsa_backend.py` | Other sparse attention families. |
| `hybrid_linear_attn_backend.py`, `hybrid_attn_backend.py`, `linear/`, `mamba/` | Wrappers that route layers to full attention or to linear/recurrent backends (GDN, Mamba2, KDA, Lightning, short conv). |
| `tbo_backend.py` | Two-batch overlap wrapper. |
| `torch_native_backend.py`, `torch_flex_backend.py` | Reference and FlexAttention paths. |
| `intel_amx_backend.py`, `xpu_backend.py`, `wave_backend.py` | Vendor-specific CPU/XPU/NPU paths. |
| `verify_mask.py`, `graph_variants.py`, `graph_utils.py` | Speculative verify masks and graph variant bookkeeping. |
| `layers/radix_attention.py` | `RadixAttention(nn.Module)`: per-layer attention module that owns RoPE, quant method, head counts and calls the backend. |

## How it works, step by step

### 1. The interface

`AttentionBackend` (`base_attn_backend.py`, line 85) is an ABC with three kinds of members:

**Metadata preparation** (the contract is documented in the class docstring):

- `init_forward_metadata(fb)`: eager entry point; by default it calls the next two.
- `init_forward_metadata_out_graph(fb, in_capture=False)`: per-iteration metadata preparation that runs *outside* the CUDA graph capture region. Backends read `in_capture` only when their capture and replay bodies differ.
- `init_forward_metadata_in_graph(fb)`: a graph-recordable, static-shape GPU op that runs inside capture and is replayed automatically.

The old `init_forward_metadata_capture_cuda_graph` / `init_forward_metadata_replay_cuda_graph` pair is removed from the ABC; out-of-tree backends must migrate.

**Forward**:

- `forward(q, k, v, layer, forward_batch, save_kv_cache=True)`: dispatches on mode. `IDLE` returns an empty tensor, `DECODE` calls `forward_decode`, `MIXED` on NPU calls `forward_mixed`, everything else calls `forward_extend`.
- `forward_decode` / `forward_extend` / `forward_mixed`: the actual kernels, implemented per backend.

**Capabilities and hooks**: `supports_ragged_verify_graph`, `supports_dcp_target_verify`, `plans_padded_extend_rows`, `max_window_sub_pools`, `window_capacity_children`, `resolve(forward_mode)`, `kv_layers`, `get_fused_kv_write_buffers`, `requires_eager_metadata`, `glue_draft_metadata`, `verify_mask`, `update_verify_buffers_to_fill_after_draft`, `get_decode_graph_variants`, and `shared_read_ends`.

The class docstring is explicit that a backend is a leaf or a wrapper: wrappers (such as `HybridLinearAttnBackend`) expose their children through `attn_backend_list`, so generic code can snapshot every backend's metadata around a captured metadata replay.

### 2. Selection

`ModelRunner._get_attention_backend` calls the registry. `ATTENTION_BACKENDS` maps a backend name to a factory decorated with `@register_attention_backend(name)`. The factories build a backend from the runner: `create_flashinfer_backend`, `create_flashattention_v3_backend`, `create_flashattention_v4_backend`, `create_trtllm_mla_backend`, `create_flashmla_backend`, `create_triton_backend`, `create_aiter_backend`, `create_dsa_backend`, `create_qsa_backend`, `create_dsv4_backend`, `create_ascend_backend`, `create_intel_xpu_backend`, and so on.

`--attention-backend` can name one backend, or separate prefill and decode backends (`prefill_attention_backend_str`, `decode_attention_backend_str` on the resolved backend). `auto` resolves from the platform, the model's attention type (MLA or MHA), dtype and flags. On Blackwell hybrid GDN models, for example, only `triton`, `trtllm_mha`, `fa4` and `flashinfer` are allowed, and the code asserts it.

`attn_backend_wrapper` (line 494) then wraps the chosen full-attention backend for special models:

- `Dots3Config` / `Step5Config` wrap through the model config's own `wrap_attention_backend`.
- MiniMax sparse wraps through `build_minimax_attn_backend`.
- Mamba-ish hybrids (Inkling, GDN, Mamba2, ZAYA1, LFM2) build a `HybridLinearAttnBackend` that routes each layer to either the full-attention backend or a linear/recurrent one (GDN, Mamba2, KDA, Lightning, short conv).
- Hybrid GDN asserts that it is not used with MLA.

### 3. The forward path

A model layer calls `RadixAttention.forward` (`radix_attention.py`, line 180):

1. If positions are given, apply RoPE. If the backend supports fused KV store and the layer allows it, RoPE also writes K/V into the cache (`create_fused_set_kv_buffer_arg`), and `save_kv_cache` becomes false.
2. Reshape K and V to `[tokens, tp_head_num, head_dim]`.
3. If this extend is running inside a breakable or full prefill CUDA graph, take the "eager attention" path: allocate output (and index output for sparse), decide LSE, and run the layer's attention wrapper.
4. Otherwise call `self.attn_backend.forward(q, k, v, self, forward_batch, save_kv_cache, **kwargs)`.

The backend reads `forward_batch.req_pool_indices`, `seq_lens`, `out_cache_loc` and its own `forward_metadata` (page tables, block tables, masks, workspace) to run the kernel.

### 4. MLA versus MHA

Two families dominate:

- **MHA** (multi-head attention): separate K and V per head. Backends: FlashAttention, FlashInfer, TRT-LLM MHA, Triton, Torch native.
- **MLA** (multi-head latent attention, DeepSeek style): one compressed latent KV per token, projected on the fly. Backends: FlashMLA, FlashInfer MLA, TRT-LLM MLA, AITER MLA, CutEDSL MLA. MLA layers have their own `RadixAttention` fields (`qk_head_dim` vs `v_head_dim`, `is_nope_layer`, RoPE only on part of the dims).

The cache pool differs too: `MLATokenToKVPool` stores one latent vector, `MHATokenToKVPool` stores K and V per head (§04).

### 5. Sparse attention

`dsa_backend.py` and the `dsa/` package implement DeepSeek sparse attention: a lightweight indexer scores tokens, the top-k are selected, and the main attention runs only over those. `qsa/` is a similar family for Qwen-style sparse attention, `minimax_sparse/` for MiniMax, `sdsa_backend.py` for another sparse variant, and `deepseek_v4_backend.py` for DeepSeek-V4. Sparse backends need extra metadata (indexer top-k, positions) and extra kernels (`index_topk_share.py`, `minimax_sparse_ops/`).

### 6. Speculative verify

During verify, a request proposes several draft tokens that must all be scored in one forward. The mask is not plain causal: each draft row may only see up to its own position. `verify_mask.py` builds it, and backends declare `supports_ragged_verify_graph` and `supports_dcp_target_verify` when they can handle the ragged layout. The decode graph runner (§05) captures those shapes.

### 7. Hybrid linear attention

Models such as GDN hybrids, Mamba2, KDA and Lightning mixes alternate full-attention layers with recurrent ones. `HybridLinearAttnBackend` holds a full-attention child and a linear-attention child, and `resolve` / layer routing sends each layer to the right one. The linear backends keep per-request recurrent state in the Mamba pool (§04) rather than a KV page table.

### 8. Two-batch overlap

`tbo_backend.py` wraps a backend so two micro-batches can share one forward step (two-batch overlap). It splits rows and calls the child backend per micro-batch, which is one reason `captured_req_width` and alignment rules exist in the graph runners.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `AttentionBackend` | `base_attn_backend.py` | `forward_metadata`, `prefill_attention_backend_str`, `decode_attention_backend_str`, `attn_backend_list`, capability flags. |
| `RadixAttention` | `radix_attention.py` | `layer_id`, `tp_q_head_num`, `tp_k_head_num`, `tp_v_head_num`, `head_dim`, `qk_head_dim`, `v_head_dim`, `scaling`, `sliding_window_size`, `attn_type`, `quant_method`, `rotary_emb`, `attn_backend`. |
| `ForwardMetadata` (per backend) | each backend | Page tables, block tables, sequence lengths, masks, workspace tensors. |
| `VerifyMask` | `verify_mask.py` | Mask for speculative verify rows. |
| `SharedReadEnds` | `base_attn_backend.py` | Enum describing how far a forward's reads extend, used for stream synchronization. |
| Registry entry | `attention_registry.py` | Backend name → factory. |

## Pseudocode

Selection, simplified:

```python
def get_attention_backend(runner):
    name = resolve_auto_if_needed(runner.server_args.attention_backend, runner)
    backend = ATTENTION_BACKENDS[name](runner)      # factory from the registry
    backend = attn_backend_wrapper(runner, backend)  # hybrid / sparse model wrapper
    return backend
```

One layer's attention, simplified:

```python
def forward(self, q, k, v, forward_batch, save_kv_cache=True, positions=None):
    if positions is not None:
        q, k = self.rotary_emb(positions, q, k)       # may also write KV
    k = k.view(-1, self.tp_k_head_num, self.qk_head_dim)
    v = v.view(-1, self.tp_v_head_num, self.v_head_dim)
    return self.attn_backend.forward(q, k, v, self, forward_batch, save_kv_cache)
```

Backend dispatch, simplified:

```python
def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True):
    if forward_batch.forward_mode.is_idle():
        return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
    if forward_batch.forward_mode.is_decode():
        return self.forward_decode(q, k, v, layer, forward_batch, save_kv_cache)
    if forward_batch.forward_mode.is_mixed() and is_npu():
        return self.forward_mixed(q, k, v, layer, forward_batch, save_kv_cache)
    return self.forward_extend(q, k, v, layer, forward_batch, save_kv_cache)
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--attention-backend` (`auto`, `flashinfer`, `fa3`, `fa4`, `flashmla`, `trtllm_mha`, `trtllm_mla`, `triton`, `aiter`, `ascend`, `torch_native`, `flex_attention`, ...) | `attention_registry.py`, `ModelRunner` | Which kernels run. |
| `--prefill-attention-backend`, `--decode-attention-backend` | `ModelRunner` | Different kernels for prefill and decode. |
| `--kv-cache-dtype` | backends, `kv_cache_dtype.py` | Kernel dtype and dequant path. |
| `--page-size` | backends, page tables | Granularity of the KV page table. |
| `--sliding-window-size` | `RadixAttention`, SWA backends | Window attention. |
| `--enable-tbo` / two-batch overlap | `tbo_backend.py` | Split rows across micro-batches. |
| `--speculative-algorithm` | verify backends | Ragged verify layouts. |
| `--enable-dp-attention` | backends, `DpPaddingMode` | DP-local attention rows. |
| `--enable-dsa` / sparse model flags | `dsa_backend.py`, `qsa`, `minimax_sparse` | Sparse attention metadata and kernels. |

## How it connects

- **← From §04:** backends read the KV pools and request tables that the memory layer owns.
- **← From §05:** the model runner chooses the backend and captures its metadata into CUDA graphs.
- **← From §07:** the model's layers are `RadixAttention` modules; MLA vs MHA comes from the model config.
- **→ To §09:** verify masks and ragged layouts serve speculative decoding.
- **→ To §12:** multimodal attention (e.g. encoder SWA replay) is a backend concern.
- **→ To §14:** backend choice is a `ServerArgs` field with platform-dependent resolution.

## Not confirmed

- The complete list of registered backend names: I read the registry and the factories, but some are platform-gated and only register on specific hardware.
- Exact capability flags per backend (ragged verify, DCP verify, padded rows) vary by backend; I described the mechanism, not a full matrix.
- The DSA/QSA/MiniMax sparse paths have their own metadata and kernel details that I only outlined.
- I did not trace the `deepseek_v4_backend` variants beyond their names and roles.
