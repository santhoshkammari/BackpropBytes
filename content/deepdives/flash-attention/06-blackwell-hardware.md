# 06. Blackwell hardware: TMEM, tcgen05, TMA and block scaling

> Scope: `flash_attn/cute/mma_sm100_desc.py`, `flash_attn/cute/blackwell_helpers.py`, `flash_attn/cute/blockscaled_utils.py`, plus the hardware primitives used across `flash_fwd_sm100.py` and `flash_bwd_sm100.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    H["SM100 / SM110 GPU"]
    H --> T["TMEM: 128 lanes x 512 columns per SM"]
    H --> M["tcgen05 tensor core"]
    H --> TM["TMA: tensor memory accelerator"]
    H --> MB["mbarrier and named barriers"]
    H --> CL["CLC: cluster launch control"]
    H --> BS["Block-scaled MMA: MXFP8"]
    M --> ID["32-bit instruction descriptor"]
    M --> SD["64-bit shared-memory descriptor"]
    M --> ACC["accumulator in TMEM"]
    T --> ACC
    T --> LD["tcgen05.ld / st / cp"]
    TM --> SMEM["shared memory"]
    SMEM --> SD
    BS --> SF["E8M0 scale factors, 32 elements per scale"]
    SF --> UT["tcgen05.cp scale-factor copies"]
    CL --> WS["hardware work distribution"]
```

Five hardware ideas carry the SM100 kernel: a separate tensor accumulator memory, an asynchronous tensor-core instruction issued by one thread, descriptors instead of pointer arithmetic, hardware copies, and block-scaled low precision.

## What this part does

- **`mma_sm100_desc.py`** builds the two descriptors that every `tcgen05.mma` takes: the 32-bit instruction descriptor (what the MMA computes) and the 64-bit shared-memory descriptor (where the operands are).
- **`blackwell_helpers.py`** wraps the actual PTX: plain and block-scaled GEMMs, the weight-stationary variant, partial GEMMs, SMEM-to-TMEM copies with inline PTX, and fences.
- **`blockscaled_utils.py`** is the host-side MXFP8 quantization that produces the FP8 operands and their E8M0 scale factors in the layout the kernel consumes.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_attn/cute/mma_sm100_desc.py` | 301 | `make_instr_desc`, `make_smem_desc_base`, `make_smem_desc_start_addr`, `mma_op_to_idesc`, the hardware enums |
| `flash_attn/cute/blackwell_helpers.py` | 1,404 | `gemm`, `gemm_blockscaled`, `gemm_ws_ts_ptx_partial`, `gemm_ptx_precomputed`, `cp_smem_to_tmem_dup_64`, `utccp_128x256b_ptx`, `tcgen05_fence_after_thread_sync` |
| `flash_attn/cute/blockscaled_utils.py` | 131 | `quantize_to_fp8_with_sf`, `quantize_v_to_fp8_with_sf`, `dequantize_*`, `interleave_sf`, `SF_VEC_SIZE = 32` |

## How it works, step by step

### 1. TMEM

Tensor memory is a per-SM buffer, separate from registers and shared memory: 128 lanes by 512 columns of 32-bit cells. On Blackwell, the MMA accumulator lives there, not in registers. That is why the forward can hold S, P, O, dP, dV, dK and dQ accumulators at the same time: they are column ranges of one TMEM allocation.

The code allocates TMEM with CUTLASS's `TmemAllocator` (from `cutlass`, not a local file), keeps a column offset per accumulator (`tmem_dP_offset`, `tmem_dV_offset`, `tmem_dK_offset`, `tmem_dQ_offset`, `tmem_S_offset`), and deallocates at the end. Only one warp may access TMEM at a time, and the code honors that: the softmax warps read and write S/P, the correction warps read and write O, the reduce warps read the accumulators.

TMEM is moved with `tcgen05.ld` (TMEM to registers), `tcgen05.st` (registers to TMEM) and `tcgen05.cp` (SMEM to TMEM). `cp_smem_to_tmem_dup_64` is a nice example: it emits `tcgen05.cp.cta_group::1.64x128b.warpx2::02_13`, which lands source row `m` at both TMEM lane `m` and lane `m + 64`, exactly the A-operand layout an M=64 `tcgen05.mma.ws` reads.

### 2. The tcgen05 MMA is asynchronous and single-threaded

One thread issues the MMA (`elect.sync` picks it), and it completes asynchronously. Completion is tracked by `tcgen05.commit` signaling an mbarrier, which the consumer warps wait on. The same thread that issues the MMA must issue the commit. `tcgen05_fence_after_thread_sync()` is the ordering fence: tcgen05 operations issued after a barrier wait are ordered behind the other threads' tcgen05 operations that preceded their arrival.

This is why the kernels are warp-specialized: the MMA warp issues and commits, and everyone else waits on barriers.

### 3. The instruction descriptor

`make_instr_desc` packs a 32-bit word:

| Bits | Field | Meaning |
|---|---|---|
| 0-1 | `sparse_id2` | Sparse operand selector; always 0 here. |
| 2 | `sparse_flag` | Sparse MMA. |
| 3 | `saturate` | Clamp the accumulator. |
| 4-5 | `c_format` | Accumulator type: F16, F32, S32. |
| 7-9 | `a_format` | A element type: F16, BF16, TF32, INT8, E4M3, E5M2, … |
| 10-12 | `b_format` | B element type. |
| 13 | `a_negate` | Negate A. |
| 14 | `b_negate` | Negate B. |
| 15 | `a_major` | A layout: K-major or MN-major. |
| 16 | `b_major` | B layout. |
| 17-22 | `n_dim` | `N >> 3`, 6 bits. |
| 24-28 | `m_dim` | `M >> 4`, 5 bits. |
| 30-31 | `max_shift` | For low-bit formats. |

The constructor accepts only CUTLASS scalar classes, not integers, and checks `M in (64, 128, 256)` and `N` a multiple of 8 up to 256. `mma_op_to_idesc` derives the same word from a CuTe `MmaOp`.

### 4. The shared-memory descriptor

`make_smem_desc_base(layout, swizzle, major)` builds the 64-bit descriptor without the address:

| Bits | Field | Meaning |
|---|---|---|
| 16-29 | `leading_byte_offset` | LBO, in 16-byte units. |
| 32-45 | `stride_byte_offset` | SBO, in 16-byte units. |
| 46-47 | `version` | Always 1 here. |
| 49-51 | `base_offset` | Always 0 here. |
| 52 | `lbo_mode` | Always 0 here. |
| 61-63 | `layout_type` | Swizzle family: none, 32B, 64B, 128B, 128B base 32B. |

The function canonicalizes the layout by dividing it by the swizzle atom shape and then validates it: for MN-major it checks the expected strides, and for K-major it checks the MN size is a multiple of 8. Bad layouts raise instead of producing a wrong descriptor. `make_smem_desc_start_addr` fills bits 0-14 with the address in 16-byte units; the comment notes the field is 15 bits on sm_107 (larger shared memory) and that sm_100/sm_103 stay under 256 KiB so the wider mask leaves them unchanged.

`smem_desc_base_from_tensor(sA, major)` is the convenience wrapper: it reads the swizzle from the tensor's iterator type and the layout from its first mode.

### 5. The GEMM helpers

`blackwell_helpers.py` is the layer between CuTe's `TiledMma` and the raw PTX:

| Helper | What it emits |
|---|---|
| `gemm(tiled_mma, acc, A, B)` | A plain `tcgen05.mma` through CuTe. |
| `gemm_w_idx` | The same with a pipeline index, acquiring and committing around the issue. |
| `gemm_blockscaled` | The MXFP8 block-scaled MMA with SFA/SFB operands. |
| `gemm_ptx`, `gemm_ptx_loop`, `gemm_ptx_partial` | Hand-written PTX variants, including partial-K loops. |
| `gemm_ws_ts_ptx_partial` | Weight-stationary MMA (`tcgen05.mma.ws`) with the A operand in TMEM. |
| `gemm_ptx_precomputed`, `gemm_ptx_precomputed_varname` | Issue from a precomputed descriptor.
| `cp_smem_to_tmem_dup_64`, `utccp_128x256b_ptx` | SMEM-to-TMEM copies for operands and scale factors. |
| `declare_ptx_smem_desc`, `declare_ptx_idesc` | Declare the descriptor registers for the inline PTX. |
| `tcgen05_fence_after_thread_sync` | The ordering fence. |

`_tcgen05_mma_kind` maps a CuTe `MmaOp` to the PTX kind string (`f16`, `tf32`, `i8`, `f8f6f4`, `mxf8f6f4`, `mxf4`, `mxf4nvf4`). The comment records a compatibility detail: cutlass-dsl versions differ on whether plain FP8 is `MmaFP8Op` or `MmaF8F6F4Op`, and both map to `f8f6f4`.

### 6. 2-CTA MMA

`cta_group::2` makes one MMA span a CTA pair in a cluster. The pair shares the accumulator: each CTA's TMEM holds a slice, and the operands come from both CTAs' shared memory (distributed shared memory). That is why the backward's `CtaSchedule` distinguishes schedules where the peers exchange dS explicitly. The cluster also shares the TMEM allocation and deallocation barriers.

### 7. TMA

The Tensor Memory Accelerator copies a multidimensional tile from global to shared memory (or back) from a descriptor, with no address arithmetic per element and no register traffic. `tensormap_utils.py` builds and patches the descriptors. For paged KV, the descriptor is rewritten per work tile so the copy reads physical pages. TMA completion is tracked through an mbarrier with an expected transaction byte count, which is why `PipelineTmaAsync` exists.

### 8. mbarriers

An mbarrier is a hardware barrier with an arrive count and a phase bit. `mbarrier.arrive`, `mbarrier.try_wait.parity` and the transaction-count variant are the primitives under every pipeline. Named barriers are the simpler sibling: a fixed barrier id, arrive and wait. `pipeline.py` (see §05) wraps both.

### 9. CLC

Cluster Launch Control is a hardware work distributor for persistent kernels: a CTA asks the hardware for the next tile instead of computing it from its block index. The scheduler in §05 uses it through `ClcDynamicPersistentTileScheduler`, and the kernel's scheduler warp consumes it.

### 10. Block scaling: MXFP8

`blockscaled_utils.py` prepares the operands for the block-scaled MMA:

- `SF_VEC_SIZE = 32`: one E8M0 scale per 32 elements, the only block size the MXFP8 kernels support.
- `_quantize_groups` computes a power-of-two scale from the group maximum, using `frexp` so a maximum just above a scale boundary is not rounded down onto it, and clamps to the E8M0 exponent range.
- `quantize_to_fp8_with_sf` scales Q and K along `head_dim` and returns the raw scales.
- `quantize_v_to_fp8_with_sf` scales V along the key axis and returns the interleaved buffer directly, because the PV MMA's orientation is different: its MN axis is channels and its K axis is keys.
- `interleave_sf` converts a K-major scale tensor into the `BlockScaledBasicChunk` atom layout: contiguous `(batch, heads, REST_M, REST_K, 32, 4, 4)`, padded to whole 128x128 tiles.

The kernel then copies the scale factors into TMEM with `tcgen05.cp` and passes them to `gemm_blockscaled`. The V comment states the limits: along-key scales depend on future keys, so noncausal attention uses this representation alone while causal attention also passes the original V; local attention and append-only KV caches are not supported.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `Major` | `mma_sm100_desc.py` | `K = 0`, `MN = 1` |
| `CFormat`, `F16F32Format`, `S8Format`, `MXF8F6F4Format` | `mma_sm100_desc.py` | The element-type encodings |
| `LayoutType` | `mma_sm100_desc.py` | Swizzle family, top 3 bits of the SMEM descriptor |
| Instruction descriptor | `make_instr_desc` | A 32-bit integer |
| Shared-memory descriptor | `make_smem_desc_base` | A 64-bit integer |
| Scale factors (SFA/SFB) | `blockscaled_utils.py` | E8M0 bytes in `(…, 32, 4, 4)` atom order |

## Pseudocode

Simplified from descriptor construction and a GEMM issue:

```python
# instruction descriptor
desc  = 0
desc |= c_format << 4
desc |= a_format << 7
desc |= b_format << 10
desc |= a_major << 15
desc |= b_major << 16
desc |= (N >> 3) << 17
desc |= (M >> 4) << 24
assert M in (64, 128, 256) and N % 8 == 0 and 8 <= N <= 256

# shared-memory descriptor
canon = logical_divide(layout, atom_shape(swizzle, major))
assert canonical_strides_match_swizzle(canon, major)
desc  = leading_byte_offset << 16
desc |= stride_byte_offset << 32
desc |= 1 << 46                      # version
desc |= layout_type << 61
desc |= (smem_addr & mask) >> 4      # start address, 16-byte units

# issue
if elect_sync():
    tcgen05_mma(idesc, smem_desc_A, smem_desc_B, tmem_acc)
    tcgen05_commit(mbarrier)
wait(mbarrier)
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `use_2cta_instrs` | config | `cta_group::1` or `::2`. |
| `sf_vec_size` | blockscaled host code | Must be 32 for the MXFP8 kernels. |
| Element types | `FwdConfig`, `BwdConfig`, descriptors | Select the descriptor encoding and the MMA kind. |
| Swizzle family | SMEM layouts | Encoded in the descriptor's top bits. |
| `max_shift` | descriptor (low-bit formats) | Shift for narrow formats. |
| `is_sparse` | descriptor | Sparse MMA flag. |

## How it connects

- **From §02 and §03**: the forward and backward kernels are built from these primitives: TMEM allocation, MMA issue, TMA loads, mbarrier pipelines.
- **From §04**: the softmax reads and writes TMEM, which is why it is organized one row per warp.
- **From §05**: every pipeline is an mbarrier ring.
- **From §07**: paged KV patches TMA descriptors; pack GQA changes TMEM layouts.
- **From §08**: MLA uses the weight-stationary MMA and the `utccp` copies.

## Not confirmed

- TMEM is documented as 128 lanes by 512 columns; the code allocates columns and the exact capacity per SM part was not verified on hardware.
- The inline-PTX paths compile only for specific cutlass-dsl versions; we did not compile them.
- The physical layout of MXFP8 scale factors is described from `interleave_sf`'s docstring and code, not from the PTX ISA document.
