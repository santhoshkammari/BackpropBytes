# 01. The front door: API, dispatch and autograd

> Scope: `flash_attn/cute/interface.py`, `flash_attn/cute/__init__.py`, `flash_attn/cute/config.py`, `flash_attn/cute/cache_utils.py`, `flash_attn/cute/cute_dsl_utils.py`, and the Python front ends `flash_attn/flash_attn_interface.py` (FA2) and `hopper/flash_attn_interface.py` (FA3). Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    A["flash_attn_func or flash_attn_varlen_func"] --> B["FlashAttnFunc.apply or FlashAttnVarlenFunc.apply"]
    B --> C["forward: _flash_attn_fwd"]
    C --> D["validate shapes, dtypes, head dims"]
    C --> E["select FwdConfig or MlaFwdConfig"]
    E --> F["choose kernel family by compute capability"]
    F --> G["FA4 SM90"]
    F --> H["FA4 SM100 or SM110"]
    F --> I["FA4 SM120"]
    F --> J["FA2 SM80 or FA3 SM90 front end"]
    C --> K["launch forward, maybe split KV"]
    K --> L{"num_splits greater than 1"}
    L -- yes --> M["combine partial O and LSE"]
    L -- no --> N["return O and LSE"]
    M --> N
    B --> O["backward: _flash_attn_bwd"]
    O --> P["preprocess: dO dot O"]
    P --> Q["main backward kernel"]
    Q --> R["postprocess: convert dQ and dKV"]
```

The front door does four jobs: normalize the call, validate what the kernel can run, choose a fully resolved configuration, and wrap the launch in an autograd function. It is also the place where the four kernel families meet behind one set of names.

## What this part does

A user calls `flash_attn_func(q, k, v, ...)` for dense tensors or `flash_attn_varlen_func(q, k, v, cu_seqlens_q=..., ...)` for a packed batch. Both are thin wrappers:

- `flash_attn_func` validates the gather-backward arguments, then calls `FlashAttnFunc.apply(...)`.
- `flash_attn_varlen_func` rejects MXFP8 `BlockScales` (only the dense entry point accepts them), validates the same arguments, then calls `FlashAttnVarlenFunc.apply(...)`.

`flash_attn/cute/__init__.py` exports only four names: `flash_attn_func`, `flash_attn_varlen_func`, `BlockScales` and `TensorwiseScales`. The FA2 and FA3 front ends live in different files and expose more variants (`qkvpacked`, `kvpacked`, `with_kvcache`). They are separate Python modules, not aliases.

What goes in:

- Q, K, V tensors, optionally Qv for MLA, plus page tables, gather indices, block-sparse metadata, scales, and auxiliary tensors for custom score and mask functions.
- Shape metadata: sequence lengths, `cu_seqlens`, `seqused`, maximum lengths.
- Policy flags: causal, local window, softcap, `num_splits`, `pack_gqa`, `deterministic`, `return_lse`.
- An optional explicit `FwdConfig` or `MlaFwdConfig`.

What comes out:

- O with the input token/head layout, and optionally LSE.
- For training, a saved context that the backward uses: Q, K, V, Qv, O, LSE, and sometimes P and row max.

## File map

| Path | What it does |
|---|---|
| `flash_attn/cute/interface.py` | The FA4 front end: `flash_attn_func`, `flash_attn_varlen_func`, `_flash_attn_fwd`, `_flash_attn_bwd`, `FlashAttnFunc`, `FlashAttnVarlenFunc`, `flash_attn_combine`, `get_scheduler_metadata`. |
| `flash_attn/cute/__init__.py` | Exports the two FA4 functions and the two scale named tuples. |
| `flash_attn/cute/config.py` | Host-only heuristic selection and validation: `FwdConfig`, `MlaFwdConfig`, `BwdConfig`, `select_fwd_config`, `select_bwd_config`, `select_mla_fwd_config`. |
| `flash_attn/cute/cache_utils.py` | `JITCache` and the file-lock helpers for the on-disk kernel cache. |
| `flash_attn/cute/cute_dsl_utils.py` | Tensor conversion, contiguity, broadcast-dimension and auxiliary-tensor metadata helpers. |
| `flash_attn/flash_attn_interface.py` | The FA2 Python API: `flash_attn_func`, `flash_attn_varlen_func`, packed variants, `flash_attn_with_kvcache`. |
| `hopper/flash_attn_interface.py` | The FA3 Python API. It imports `flash_attn_3._C` and falls back to a Triton AMD path when `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`. |

## How it works, step by step

### 1. Normalize the tensors

`_flash_attn_fwd` starts by making Q, K, V and Qv contiguous in the last dimension (`maybe_contiguous`). It reads the layout from the tensor rank:

- Rank 4 means `(batch, seqlen, heads, head_dim)`.
- Rank 3 means `(total_tokens, heads, head_dim)` for varlen.
- For paged KV, K and V are `(num_pages, page_size, heads_kv, head_dim)` and the page size comes from `v.shape[1]`.

It then checks dtype, device, and whether Q, K and V agree on the head count rules. `torch2cute_dtype_map` maps `float16`, `bfloat16`, `float32`, `float8_e4m3fn` and `float8_e5m2` to CuTe types.

### 2. Reject what the kernel cannot run

The checks are explicit and fail with an assertion, not a silent fallback:

- `arch // 10` must be in `[8, 9, 10, 11, 12]`.
- On SM90 and SM100/SM110, head dimensions are range-checked by `_validate_head_dims`. SM100/SM110 allow the standard range up to 128, the DeepSeek shape `(192, 128)`, and a special `(256, 256)` shape.
- FP8 is allowed only on SM100 in the FA4 path.
- Qv (the MLA query-value operand) needs SM100/SM110, or SM120 with `(128, 512)`.
- Block sparsity and Qv cannot be combined.
- Local attention and Qv cannot be combined.
- A paged sequence must keep `page_table.shape[1] * page_size` below 32-bit range.

### 3. Resolve causal and local windows

`_resolve_causal_local_window` turns the user's `(causal, window_left, window_right)` into a canonical form. `None` or `-1` means unbounded on that side. `causal=True` forces the right side to zero. A non-causal window with a right side of zero becomes plain causal. A `mask_mod` replaces both causal and window settings.

`_clamp_local_window` then clamps each side to the longest sequence it can see. This matters because the kernel does 32-bit position arithmetic; an unclamped `2**31 - 1` would wrap.

### 4. Choose a configuration

`_get_fwd_config` builds `FwdHeuristicInputs` from host metadata only: architecture, SM count, dtype, head dimensions, head counts, batch and token totals, maximum sequence lengths, feature bits, and the environment knobs. `select_fwd_config` then returns a `FwdConfig`:

- Tile M and N.
- Whether PV MMA reads A from registers or shared memory (`mma_pv_is_rs`).
- Whether K and V loads overlap inside a warp group (`intra_wg_overlap`).
- Q stages, KV stages.
- Whether to pack GQA.
- Whether to use the CLC scheduler or a static persistent scheduler.
- Whether to use TMA for the output.
- Whether to ping-pong the S stages.
- Number of split-KV splits.
- Register budgets per warp role.
- Whether to emulate `exp2` and where to start.

The docstring of `config.py` states the contract: selection must not read tensor contents, synchronize CUDA, or allocate device memory. An explicit config is validated, not normalized. If the caller passes scheduler metadata, an explicit config is rejected because the metadata assumes the default choices.

### 5. Dispatch on architecture

Inside `_flash_attn_fwd`, the forward class is chosen by compute capability:

| Compute capability | Forward class |
|---|---|
| SM80 | `FlashAttentionForwardSm80` |
| SM90 | `FlashAttentionForwardSm90` |
| SM100/SM110 | `FlashAttentionForwardSm100`, or an MLA class, or `FlashAttentionForwardHd512Sm100` |
| SM120 | `FlashAttentionForwardSm120`, or an hd512 class |

The MLA branch is not a separate public function. It is selected when `qv` is not `None`, or when K and V are the same tensor with a 512-wide value dimension. In that case the interface routes to `FlashAttentionMLAForwardSm100`, `FlashAttentionMLAForward1CtaSm100`, `FlashAttentionMLAForward1CtaKb64Sm100`, or the SM120 hd512 MLA path.

### 6. Launch, split and combine

If `num_splits > 1`, the interface allocates FP32 partial output and partial LSE tensors, launches the forward kernel with one split per CTA group, then calls `flash_attn_combine`. The combine kernel merges the partials:

```text
m = max(lse_i)
num = sum(exp(lse_i - m) * O_i)
den = sum(exp(lse_i - m))
O = num / den
lse = m + log(den)
```

This is the same log-sum-exp merge that a backward uses. `flash_attn_combine` is public in `interface.py`, so a caller can merge its own partials.

### 7. Autograd

`FlashAttnFunc.forward` calls `_flash_attn_fwd`, then saves for backward: `q, k, v, qv, out, lse, p, row_max, o_lo, gather_kv_indices, learnable_sink` and any auxiliary tensors. It also stores the policy fields (`causal`, window, softcap, `deterministic`, `score_mod`, `mask_mod`, block-sparse metadata, gather chunking). `set_materialize_grads(False)` avoids allocating zero gradients for unused outputs.

`FlashAttnFunc.backward` calls `_flash_attn_bwd` with `dout` and `dlse`. The backward returns gradients for Q, K, V, Qv, the sink, and the auxiliary tensors, in the same order as the forward inputs.

`FlashAttnVarlenFunc` is the same pattern with `cu_seqlens`, `seqused`, page table and scheduler metadata added. It saves the same tensors plus the varlen metadata.

### 8. Backward orchestration

`_flash_attn_bwd` is not one kernel:

1. **Preprocess**: compute `dPsum = rowsum(dO * O)` and prepare LSE for the main kernel. This is `flash_bwd_preprocess.py`.
2. **Main backward**: run the architecture-specific kernel (`FlashAttentionBackwardSm80`, `Sm90`, `Sm100`, `Sm120`) or the MLA backward.
3. **Postprocess**: convert the FP32 dQ accumulation and, for GQA, the dK/dV accumulation into the output dtypes. This is `flash_bwd_postprocess.py`.

The backward config is its own `BwdConfig`, chosen by `select_bwd_config`. The legacy tile, stage, MMA-layout and thread-count arguments are still accepted by `_flash_attn_bwd`, but the docstring says they are ignored: `BwdConfig` owns them. `V_in_regs` is the only one still read, as an SM90 request.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `FwdConfig` | `config.py` | `device_capacity`, `tile_m`, `tile_n`, `mma_pv_is_rs`, `intra_wg_overlap`, `q_stage`, `pack_gqa`, `use_clc_scheduler`, `is_static_persistent`, `use_tma_o`, `use_s_ping_pong`, `num_splits`, `use_2cta_instrs`, `registers`, `ex2_emu_freq`, `kv_stage`, `use_swapab`, `use_dynamic_varlen`, `lpt_global` |
| `MlaFwdConfig` | `config.py` | `kernel` (`"2cta"`, `"1cta"`, `"1cta_kb64"`), `tile_m`, `tile_n`, `q_stage`, `num_splits`, `pack_gqa`, `use_clc_scheduler`, `s_ahead` |
| `BwdConfig` | `config.py` | `tile_m`, `tile_n`, stages for Q, dO and P/dS, the three SwapAB flags, MMA atom layouts, thread count, `dQ_single_wg`, `V_in_regs`, `cluster_size`, `spt`, `pack_factor`, `head_loop`, `fold_LSE_dPsum`, `registers` |
| `FwdHeuristicInputs` | `config.py` | All host-visible facts the selector may read; no device tensor contents. |
| `SchedulerMetadataTensorsTorch` | `prepare_scheduler.py` | Per-batch split counts, L2 head counts, tile-count semaphore, block-to-batch lookup. |

## Pseudocode

Simplified from `flash_attn_func` and `FlashAttnFunc`:

```python
def flash_attn_func(q, k, v, qv=None, causal=False, window=(-1, -1), ...):
    check_gather_args(q, qv, gather_indices, recompute_p, token_chunk)
    return FlashAttnFunc.apply(q, k, v, qv, ..., causal, window, ...)

class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ...):
        out, lse, p, row_max, o_lo = _flash_attn_fwd(q, k, v, ...)
        ctx.save_for_backward(q, k, v, qv, out, lse, p, row_max, o_lo, ...)
        ctx.causal = causal
        ctx.window = window
        ctx.deterministic = deterministic
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, qv, out, lse, p, row_max, o_lo, ... = ctx.saved_tensors
        dq, dk, dv, dqv, dsink, ... = _flash_attn_bwd(
            q, k, v, out, dout, lse, softmax_scale=..., causal=ctx.causal, ...
        )
        return dq, dk, dv, dqv, dsink, ...
```

Simplified from `_flash_attn_fwd`:

```python
def _flash_attn_fwd(q, k, v, qv=None, ...):
    q, k, v, qv = map(maybe_contiguous, (q, k, v, qv))
    arch = _get_device_arch()                  # FLASH_ATTENTION_ARCH or device capability
    causal, local, wl, wr = _resolve_causal_local_window(causal, wl, wr, mask_mod)
    wl, wr = _clamp_local_window(local, wl, wr, max_q, max_k)
    config, inputs = _get_fwd_config(config=config, arch=arch, ...)
    if qv is not None or is_shared_kv_512(k, v):
        kernel = choose_mla_kernel(config, ...)
    elif arch // 10 in (10, 11):
        kernel = choose_sm100_kernel(config, ...)
    elif arch // 10 == 9:
        kernel = FlashAttentionForwardSm90(config, ...)
    elif arch // 10 == 8:
        kernel = FlashAttentionForwardSm80(config, ...)
    else:
        kernel = choose_sm120_kernel(config, ...)
    out, lse, p, row_max, o_lo = kernel(...)
    if config.num_splits > 1:
        out, lse = flash_attn_combine(out_partial, lse_partial)
    return out, lse, p, row_max, o_lo
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `FLASH_ATTENTION_ARCH` | `interface.py`, `_get_device_arch` | Overrides kernel selection, e.g. `sm_80`, `sm_100`. Does not change the compilation target. |
| `CUTE_DSL_ARCH` | CuTe DSL compilation | Compilation target when there is no GPU. |
| `FLASH_ATTENTION_NUM_SMS` | `cute_dsl_utils.get_num_sms_for_selection` | Target-SM count for config selection on a CPU-only compile. |
| `FLASH_ATTENTION_MLA_1CTA` | `interface.py` | Forces the MLA 1CTA choice when set to `1`. |
| `FA_DISABLE_2CTA` | `cute/utils.py` | Disables the 2-CTA MMA heuristic. |
| `FA_DISABLE_S_PING_PONG` | `cute/utils.py` | Disables the S-stage ping-pong schedule. |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | FA3 front end, setup | Uses the Triton AMD path instead of the Hopper CUDA extension. |
| `FA_LOG_LEVEL` | `cute/fa_logging.py` | Controls FA4 debug logging. |
| `CUTE_DSL_PTXAS_PATH` | `interface.py`, `cute_dsl_ptxas.py` | Patches compilation to dump PTX and use a system `ptxas`. |
| `num_splits` | public API | Split-KV count; `1` disables splitting, `< 1` asks for automatic selection in some paths. |
| `pack_gqa` | public API | `None` lets the heuristic decide, `True`/`False` forces packing. |
| `config` | public API | Explicit `FwdConfig` or `MlaFwdConfig`; validated and used as given. |

## How it connects

- **From §04 and §05**: the config owns tile sizes, stages, split count and scheduler choice. `interface.py` passes the resolved config into `FlashAttentionForward*`.
- **From §02 and §03**: the autograd wrapper is the only caller of the forward and backward launch helpers. The saved LSE and (sometimes) P are what the backward consumes.
- **From §07 and §08**: paged KV, Qv, pack GQA and MLA are all selected here through shape checks and config policy, not through separate public functions.
- **From §09, §10 and §11**: the FA2/FA3/Triton front ends are parallel APIs. The FA4 `interface.py` does not import them at run time; the package installation decides which extension exists.

## Not confirmed

- The exact installed package layout (which front end a given wheel exposes) is a packaging decision and was not verified by building the package.
- The full set of `flash_attn_3` build flags is documented in `hopper/setup.py`; this section lists only the environment variables that the source reads.
- We did not run the kernels on a GPU. Claims about which path a given GPU takes come from the dispatch code, not from execution.
