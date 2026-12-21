# 08. MLA: latent attention, absorbed

> Scope: `flash_attn/cute/flash_fwd_mla_sm100.py`, `flash_fwd_mla_1cta_sm100.py`, `flash_fwd_mla_1cta_kb64_sm100.py`, `flash_bwd_mla_sm100.py`, `flash_bwd_mla_dk_sm100.py`, `flash_bwd_mla_dq_dqv_sm100.py`, `flash_bwd_mla_dq_dqv_sm100_h64.py`, plus `flash_fwd_hd512_sm100.py` from §07. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    Q["Q (rope part + latent part)"] --> QK["QK MMA"]
    Qv["Qv"] --> QvV["QvV MMA"]
    K["K latent"] --> QK
    V["V latent"] --> QvV
    QK --> S["S = Q Kᵀ, zero-init"]
    QvV --> S["S += Qv Vᵀ (dv0 then dv1)"]
    S --> SM["softmax"]
    SM --> P["P"]
    P --> PV["PV MMA"]
    V --> PV
    PV --> O["O"]
    subgraph BWD["Backward: three kernels"]
        M["main sparse-MLA backward<br/>recompute S, dP, dV"]
        DK["dK GEMM kernel"]
        DQ["dQ + dQv GEMM kernel"]
        M --> DK
        M --> DQ
    end
```

MLA is not attention with a bigger head dimension. It is attention where the key/value live in a compressed latent space, and the kernel absorbs the up-projections into the two MMAs it already runs.

## What this part does

Multi-head latent attention (DeepSeek) compresses K and V into a shared low-rank latent. A query has a rope part and a latent part; the score is `Q Kᵀ + Qv Vᵀ`, where `Qv` is a second query operand that multiplies V directly. The output is `P V`.

The "absorbed" formulation avoids ever materializing the up-projected K and V. The kernel computes:

```text
S = Q Kᵀ + Qv Vᵀ
O = softmax(S) V
```

with K and V kept as the latent tensors. That is why the forward file has two MMAs for S (`mma_S` and `mma_PVt`, plus the QvV legs) instead of one.

What goes in: Q, the latent K and V, Qv, optional rope-part Q, page table, `cu_seqlens`, top-k indices for sparse gather, and a `MlaFwdConfig`.

What comes out: O (often 512 wide) and LSE; for training, the saved tensors the backward needs.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_attn/cute/flash_fwd_mla_sm100.py` | 3,417 | 2-CTA absorbed forward (`FlashAttentionMLAForwardSm100`), with relay warp, TMA and paged loads |
| `flash_attn/cute/flash_fwd_mla_1cta_sm100.py` | 3,569 | 1-CTA absorbed forward (`FlashAttentionMLAForward1CtaSm100`), weight-stationary MMA, packed TMEM |
| `flash_attn/cute/flash_fwd_mla_1cta_kb64_sm100.py` | 2,307 | 1-CTA variant with KV block 64 (`...Kb64Sm100`) |
| `flash_attn/cute/flash_bwd_mla_sm100.py` | 3,375 | Main sparse-MLA backward (`FlashAttentionSparseMLABackwardSm100`) |
| `flash_attn/cute/flash_bwd_mla_dk_sm100.py` | 1,195 | `dKGemmKernel`: the dK GEMM alone |
| `flash_attn/cute/flash_bwd_mla_dq_dqv_sm100.py` | 1,311 | `dQdQvGemmKernel`: dQ and dQv together |
| `flash_attn/cute/flash_bwd_mla_dq_dqv_sm100_h64.py` | 1,294 | `dQdQvGemmKernelH64`: the 64-row variant |

That is 16,468 lines for MLA alone, about a quarter of `flash_attn/cute/`.

## How it works, step by step

### 1. The 1-CTA forward: what the header comment says

The file header of `flash_fwd_mla_1cta_sm100.py` is the best short description of the design in the repo:

- **M = 64, weight-stationary MMA.** It uses `tcgen05.mma.ws` so the accumulators use "Layout E" packed TMEM: a 64 x N accumulator stored as physical 128 lanes x N/2 columns. That is the same per-CTA packing the 2-CTA kernel produces, so the softmax, correction and epilogue logic carry over nearly unchanged.
- **No cluster.** Every CTA owns a full 64-row m-tile and loads full K/V tiles.
- **V latent loaded once per n_block.** The P V GEMM reads the same `sV` bytes through a byte-identical MN-major descriptor view `sVt`, so there is no V transpose reload.
- **S is built in three steps.** `QK[zero_init] → QvV(dv0) → QvV(dv1)`. The rope-part Q is staged into TMEM once per m-tile with `tcgen05.cp`, duplicated across lane halves, and QK is one N=128 ws MMA with its A operand in TMEM, reading a unified (128, hdim) `sK` slot filled by a single TMA box per n_block. Without a rope part (`has_qk=False`), `QvV(dv0)` zero-inits S instead of QK.
- **A measured alternative was rejected.** The header notes that a two-phase SS QK path with a half-size `sK` was slower on every measured shape, and points to `AI/SPARSE_MLA_1CTA.md`, "Alternatives measured and not taken".

### 2. The 1-CTA forward: shapes and resources

Also from the header:

- Varlen: `cu_seqlens` or `seqused` on either side, independently. Q-side varlen uses `SingleTileVarlenScheduler`, and under `cu_seqlens_q` the O store falls back to per-row predication because a bulk TMA box would race on rows belonging to the next sequence.
- Paged KV at any page size: TMA when `page_size == tile_n` (the page index becomes a descriptor coordinate), otherwise a `cp.async` gather by a dedicated 4-warp load warp group (warps 12-15) reusing `PagedKVManager`.
- Sparse top-k gather (MQA, at most 64 Q heads, inference): one tile is one token's heads padded to 64 in-kernel, with `qheads_first_tma_view` zero-filling or dropping padded rows. The `cp.async` warp group gathers K/V rows by index and builds a per-n_block validity bitmask (`0 <= idx < seqlen_k_limit`, causal folded in) that the softmax warps apply to S. No split-KV on this path.
- Not supported: P/rowmax emission and local attention. `pack_gqa` is supported for any ratio up to 128.
- Shared memory is about 226 KB: `sQv` 64K + `sV` 128K (one n_block) + `sP` 16K + stats, plus a unified `sK` 16K whose first half doubles as the Q staging buffer when there is a rope part.
- TMEM: 384 of 512 columns (416 with a rope part): S two stages x 64 columns + O two dv-splits x 128 columns, Layout E packed, plus 32 columns of duplicated Q.

### 3. The 2-CTA forward

`flash_fwd_mla_sm100.py` is the cluster variant. It has the same conceptual pipeline plus a `relay` warp and `relay_inner`, which hands tiles between the CTAs of the pair. Its load path has TMA, paged TMA and `cp.async` gather (`cpasync_gather_load_KV`, `cpasync_paged_load_KV`). Its softmax and correction loops are the same shape as the 1-CTA file's.

The interface chooses among `2cta`, `1cta` and `1cta_kb64` through `MlaFwdConfig.kernel`, and `FLASH_ATTENTION_MLA_1CTA=1` forces the 1-CTA choice.

### 4. The backward: three kernels, not one

The MLA backward is split by GEMM:

| Kernel | File | What it computes |
|---|---|---|
| Main | `flash_bwd_mla_sm100.py` | Recomputes S, computes dP, accumulates dV, and writes dS. `mma_recompute_S`, `mma_recompute_dP`, `mma_dV_leg1`, `mma_dV_leg2` are the steps. |
| dK | `flash_bwd_mla_dk_sm100.py` | `dK = dSᵀ Q` as a standalone GEMM. |
| dQ + dQv | `flash_bwd_mla_dq_dqv_sm100.py` | `dQ = dS K` and `dQv = dS V` together. |

The main kernel is sparse-aware: it gathers KV blocks by top-k index (`CpasyncGatherKVManager`), has a CLC scheduler warp, a relay warp, and the same warp-role pattern as the dense backward. `dVacc_store` writes the dV accumulator through TMEM.

### 5. The dQ + dQv GEMM in detail

The module docstring of `flash_bwd_mla_dq_dqv_sm100.py` gives the contract:

```text
Inputs:
  dS:     [batch, seqlen_q, nheads, top_k] or [total_q, nheads, top_k]
  K:      [batch, seqlen_k, hdim]          or [total_k, hdim]
  V:      [batch, seqlen_k, hdim_v]        or [total_k, hdim_v]
  IdxTopK:[batch, seqlen_q, top_k]         or [total_q, top_k]
Outputs:
  dQ:     [batch, seqlen_q, nheads, hdim]   or [total_q, nheads, hdim]
  dQv:    [batch, seqlen_q, nheads, hdim_v] or [total_q, nheads, hdim_v]
```

Everything is known at compile time except `seqlen_q`, which is the batch dimension of the grid. Representative numbers: 128 heads, hdim 64, hdim_v 512, top_k 2048.

It launches a cluster of shape (1, 2) with an MMA tile of 128x256 so that one cluster covers the full dQv MMA. dS is loaded by TMA and multicast across the CTAs. Cluster 0 also runs the dQ MMA with a 128x64 tile. K and V are loaded with `cp.async` through `CpasyncGatherKVManager`. The class sets `ptxas_options = "-O2"` with a comment that this is part of the compile key: 4064 bytes per thread spilled at the default level, 0 at -O2, and 3.0-4.2x faster on GB300.

### 6. The dK GEMM

`dKGemmKernel` is adapted from a CUTLASS example, with the NVIDIA copyright header kept. It is a single-GEMM kernel with a TMEM epilogue: `epilogue_scatter_reduce` scatters and reduces the dK tile into global memory, because several query blocks contribute to the same K rows. `check_can_implement` validates the configuration. It uses the CUTLASS epilogue helpers (`epilogue_tmem_copy_and_partition`, `epilogue_smem_copy_and_partition`) rather than reimplementing them.

### 7. Sparse MLA

The MLA kernels are the sparse ones in this tree. `topk_gather_kv.py` provides `CpasyncGatherKVManager`, which loads K/V rows by index. In the forward, the gather warp group also builds the validity bitmask that the softmax applies. In the backward, the main kernel gathers with the same manager. The block-sparse machinery of §12 is the dense-attention counterpart; MLA uses top-k indices.

### 8. Why hd512 is in this family

The DeepSeek MLA value path is 512 wide. `FlashAttentionForwardHd512Sm100` (§07) subclasses the MLA 1-CTA forward and changes the accumulator layout and load path for that width. The interface accepts the special (128, 512) head-dim pair on SM120 and the (192, 128) DeepSeek pair on SM100.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `MlaFwdConfig` | `config.py` | `kernel` (`"2cta"`, `"1cta"`, `"1cta_kb64"`), `tile_m`, `tile_n`, `q_stage`, `num_splits`, `pack_gqa`, `use_clc_scheduler`, `s_ahead` |
| `FlashAttentionMLAForward1CtaSm100` | `flash_fwd_mla_1cta_sm100.py` | Tile sizes, TMEM layout, shared storage, softmax and correction loops |
| `FlashAttentionMLAForwardSm100` | `flash_fwd_mla_sm100.py` | The 2-CTA variant plus relay |
| `FlashAttentionSparseMLABackwardSm100` | `flash_bwd_mla_sm100.py` | Backward tiles, dV accumulator, gather manager, warp roles |
| `dQdQvGemmKernel` | `flash_bwd_mla_dq_dqv_sm100.py` | `nheads`, `head_dim_k`, `head_dim_v`, `top_k`, `ptxas_options` |
| `dKGemmKernel` | `flash_bwd_mla_dk_sm100.py` | The dK tile shape and epilogue configuration |

## Pseudocode

Simplified from the 1-CTA forward:

```python
def mla_forward_step(Q, Qv, K, V, m_block, n_block):
    # Q rope part staged into TMEM once per m-tile
    stage_q_rope_to_tmem(Q_rope)                 # tcgen05.cp, duplicated lane halves
    S = mma_ws(A=Q_in_tmem, B=K_unified_sK, zero_init=True)   # one N=128 ws MMA
    S += mma(A=Qv, B=V, dv=0)
    S += mma(A=Qv, B=V, dv=1)
    P, scale = softmax_step(S)
    O = O * scale + mma(A=P, B=V_view_sVt)        # V read through an MN-major view
    return O
```

Simplified from the backward split:

```python
def mla_backward(q, k, v, qv, out, dout, lse, idx_topk):
    dPsum = rowsum(dout * out)
    dS = main_kernel(q, k, v, qv, out, dout, lse, dPsum, idx_topk)   # recompute S, dP, dV
    dK = dk_gemm(dS, q, idx_topk)                                   # dSᵀ Q
    dQ, dQv = dq_dqv_gemm(dS, k, v, idx_topk)                       # dS K and dS V
    return dQ, dK, dQv
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `MlaFwdConfig.kernel` | config | `2cta`, `1cta` or `1cta_kb64`. |
| `FLASH_ATTENTION_MLA_1CTA` | `interface.py` | Forces the 1-CTA choice when set to 1. |
| `pack_gqa` | public API / config | Packing, up to ratio 128 on the 1-CTA path. |
| `num_splits` | config | Split-KV; not on the sparse 1-CTA path. |
| `s_ahead` | `MlaFwdConfig` | S-stage lookahead. |
| `q_stage` | `MlaFwdConfig` | Q buffering. |
| `use_clc_scheduler` | `MlaFwdConfig` | Hardware scheduler. |
| `page_size`, `page_table` | public API | Paged KV, any page size. |
| `top_k`, `idx_topk` | public API | Sparse gather width. |

## How it connects

- **From §01**: `interface.py` selects the MLA class from `qv is not None` or a shared-KV 512 shape, and resolves `MlaFwdConfig`.
- **From §02**: the dense forward's helpers (softmax, correction, descent) are reused or mirrored.
- **From §03**: the MLA backward is a different decomposition from the dense backward: dV in the main kernel, dK and dQ/dQv in separate GEMM kernels.
- **From §06**: weight-stationary MMA, `tcgen05.cp`, and packed TMEM layouts are Blackwell primitives.
- **From §07**: paged KV and pack GQA are shared; hd512 lives in both sections.
- **From §12**: sparse MLA is the top-k form; block sparsity is the block-mask form.

## Not confirmed

- The exact SMEM and TMEM numbers are quoted from the file header for one configuration; other shapes differ.
- The claim that the two-phase SS QK path is slower is the authors' measurement, not ours.
- The backward's internal split between the main kernel and the two GEMM kernels was read from the files' interfaces; no run was made to time them.
