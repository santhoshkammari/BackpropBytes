# 02. FA4 forward on Blackwell: the SM100 kernel

> Scope: `flash_attn/cute/flash_fwd.py` (the shared forward base and the SM80 implementation) and `flash_attn/cute/flash_fwd_sm100.py` (the SM100/SM110 forward). The SM90 and SM120 forwards are mentioned only where they share the base. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    A["FlashAttentionForwardSm100.__call__"] --> B["check shapes, dtypes, head dims"]
    B --> C["build SMEM layout and tiled MMAs"]
    C --> D["build TMA atoms for Q, K, V, O"]
    D --> E["build pipelines: Q, KV, S/P/O, O acc, correction, epilogue"]
    E --> F["kernel launch with 16 warps"]
    F --> G["scheduler warp: get work tile"]
    F --> H["load warps: TMA Q and KV"]
    F --> I["MMA warp: QK then PV"]
    F --> J["softmax warps 0-3 and 4-7"]
    F --> K["correction warps 8-11"]
    F --> L["epilogue warp 13"]
    I --> M["S and O in TMEM"]
    J --> M
    K --> M
    M --> L
    L --> N["O and LSE in global memory"]
```

The SM100 forward is not one loop run by every warp. It is a small factory: one warp issues tensor-core work, four warps load data, eight warps do softmax and correction, and one warp stores results. They meet at mbarriers around TMEM.

## What this part does

This is the dense FA4 forward for SM100/SM110. It computes:

```text
O = softmax(scale * Q Kᵀ + mask) V
```

with optional causal or local masking, varlen, GQA, paged KV, split-KV, FP8 or MXFP8, custom score and mask functions, learnable sinks, and block sparsity. The same class is also the base for several specialized paths: the SwapAB decode kernel, the hd512 decode kernel, and some MLA pieces reuse its helpers.

What goes in:

- Q, K, V as CuTe tensors, with optional page table, `cu_seqlens`, `seqused`, block-sparse metadata and descale tensors.
- Softmax scale, window bounds, optional learnable sink.
- A fully resolved `FwdConfig`: tile sizes, Q stage count, KV stage count, whether to pack GQA, whether to use 2-CTA MMA, whether to ping-pong S, register budgets, and the scheduler choice.

What comes out:

- O in the requested output dtype.
- LSE in FP32, one value per query row and head.
- For training, optionally P and row max saved by the interface for the backward.

## File map

| Path | What it does |
|---|---|
| `flash_attn/cute/flash_fwd.py` | `FlashAttentionForwardBase`: shared tensor/layout setup, masking, `compute_one_n_block`, load helpers. Also `FlashAttentionForwardSm80`, the SM80 implementation. |
| `flash_attn/cute/flash_fwd_sm100.py` | `FlashAttentionForwardSm100`: TMEM allocation, warp roles, Q/K/V loads, QK and PV MMA, softmax loop, correction loop, epilogue, scheduler warp. |
| `flash_attn/cute/flash_fwd_sm90.py` | SM90 forward, a sibling built on the base class. |
| `flash_attn/cute/flash_fwd_sm120.py` | SM120 forward, built on the SM80 class. |
| `flash_attn/cute/softmax.py` | `Softmax` and `SoftmaxSm100`, the online-softmax math used by the warps. |
| `flash_attn/cute/mask.py` | `AttentionMask`, the causal, local, seqlen and `mask_mod` paths. |
| `flash_attn/cute/block_info.py` | `BlockInfo`: which KV blocks a Q block must visit. |
| `flash_attn/cute/seqlen_info.py` | `SeqlenInfoQK`: offsets and lengths for varlen or padded batches. |
| `flash_attn/cute/pipeline.py` | Pipeline wrappers with index/phase shortcuts. |
| `flash_attn/cute/tile_scheduler.py` | Work-tile assignment. |

## How it works, step by step

### 1. Host setup: `__call__`

`FlashAttentionForwardSm100.__call__` is the host-side method. It does not compute attention. It prepares a compiled kernel:

1. **Re-order the tensor modes.** Q arrives as `(b, s, h, d)` or `(total, h, d)`. The kernel wants `(s, d, h, b)` or `(total, d, h)`. It uses `cute.select` with a mode permutation, not a copy.
2. **Check type consistency.** Q and K must have the same element type. Unless QK is block-scaled, V must match too.
3. **Build the tiled MMAs.** `make_trivial_tiled_mma` from CUTLASS builds the QK and PV atoms for the chosen dtypes, accumulator types, major modes and CTA group (one or two CTAs).
4. **Build SMEM layouts.** Q is the A operand of QK; K is the B operand; P is the A operand of PV; V is the B operand. O has its own epilogue layout.
5. **Build TMA atoms.** Q, K, V and O get TMA descriptors when the config uses TMA. K and V can share a physical SMEM ring when their head dimensions match.
6. **Pack GQA.** If `pack_gqa` is set, `pack_gqa_layout` folds the query heads of each KV head into the sequence mode of Q, O and LSE.
7. **Allocate TMEM.** `TmemAllocator` reserves the columns for S/P, O, scale factors and the optional P @ ones accumulator.
8. **Build pipelines.** Q stages, KV stages, S/P/O stages, O accumulator, P last split, correction, epilogue, and block-sparse handshakes.
9. **Launch.** The grid is `(work tiles * cluster size, splits, 1)`; the block has 16 warps on the common path.

The call is JIT-compiled by CuTe DSL and cached. `cache_utils.py` holds an in-memory `JITCache`; `_needs_compile` checks memory and disk.

### 2. The warp roles

`FlashAttentionForwardSm100._setup_attributes` assigns warp ids:

| Warp ids | Role |
|---|---|
| 0-3 | Softmax warp group for Q stage 0 |
| 4-7 | Softmax warp group for Q stage 1 |
| 8-11 | Correction warp group: rescale O, run the epilogue |
| 12 | MMA warp: issues QK and PV |
| 13 | Epilogue warp (when correction warps do not own the epilogue) |
| 14 | Load warp: TMA for Q, K, V |
| 15 | Empty warp, or the CLC scheduler warp |

The assignment is not fixed for every config. If `q_stage == 1`, the second softmax group becomes load/empty warps. If the correction group owns the epilogue, warp 13 is freed. If CLC scheduling is on, one empty warp runs the hardware scheduler. The code recomputes the thread count after these choices.

### 3. The MMA warp

The MMA warp runs `mma()`. It has two jobs:

- **QK**: issue `S = Q Kᵀ` into one of two TMEM S slots. With S ping-pong, the slot is `block_count & 1`; otherwise it is the Q stage.
- **PV**: issue `O += P V` into the O TMEM accumulator. The P operand comes from TMEM, so the softmax warps only have to write P back to TMEM, not to shared memory.

The MMA warp also handles the accumulate flag. For the first KV block of a tile, PV zero-initializes O; later blocks accumulate. It commits the S/P/O pipeline after each issue, so the softmax and correction warps know when a slot is full or free.

### 4. The softmax warps

The two softmax groups run `softmax_loop()` and `softmax_step()`. Each group owns one Q stage, and with S ping-pong they alternate on S slots.

For each KV block, a softmax warp:

1. Waits for the S slot to be full.
2. Loads the S tile from TMEM into registers.
3. Applies `score_mod`, then the mask function, if present.
4. Computes the new row maximum and the rescale factor.
5. Publishes the rescale factor to the correction warps through the SM-stats pipeline.
6. Computes `P = exp2(S * scale_log2 - row_max * scale_log2)`.
7. Converts P to the input dtype and stores it back to TMEM for PV.
8. Updates the row sum.

The maximum can come from software (`fmax` over the tile) or from `tcgen05.ld.red`, which returns the row max as a side result of the TMEM load. The code uses the hardware reduction when there is no mask function.

### 5. The correction warps

The correction group runs `correction_loop()`. When the softmax maximum grows, the old O accumulator is wrong by a factor:

```text
scale = exp2((row_max_old - row_max_new) * softmax_scale_log2)
O = O * scale
```

`correction_rescale()` reads O from TMEM in 16-column chunks, multiplies pairs of FP32 values with `mul_packed_f32x2`, and writes it back. `correction_epilogue()` then applies the final normalization, converts to the output dtype, stages to shared memory, and hands off to the TMA store or the direct global store.

The correction warps are why the softmax warps do not have to wait for O to be rescaled. The two groups run ahead of each other, with the SM-stats pipeline carrying the scale factors.

### 6. The load warp

The load warp issues TMA copies for Q and K/V. Q is loaded once per Q tile. K and V are loaded per KV block into a circular SMEM buffer with `kv_stage` stages. For paged KV, the load path resolves the page table and rewrites the TMA descriptor per work tile, so the kernel reads physical pages without a separate gather kernel.

The code also supports non-TMA loads for cases where TMA cannot express the layout, and `paged_kv_non_tma` when the page size does not match the tile.

### 7. The scheduler warp

The scheduler warp gets work tiles from the tile scheduler and publishes them to the other warps. The forward can use:

- `SingleTileScheduler`: one work tile per CTA, grid-sized.
- `StaticPersistentTileScheduler`: CTAs loop over tiles with a fixed stride.
- `SingleTileLPTScheduler`: longest-processing-time order, optional CLC hardware scheduling.
- `SingleTileVarlenScheduler` and `DynamicPersistentVarlenScheduler`: varlen work decoded from `cu_seqlens` or per-batch block counts.

The scheduler returns a `WorkTileInfo` with `(tile_idx, split_idx, is_valid)`. The kernel turns that into `(m_block, head, batch, split)`.

### 8. The epilogue

`epilogue_s2g()` and `_store_O_to_gmem()` write O. The path depends on the config:

- TMA store from shared memory.
- Direct global store with a tiled copy when TMA is not usable, for example a ragged varlen tile that would write past its sequence.
- Correction warps can own the epilogue instead of a dedicated warp.

LSE is written separately, one value per row and head.

### 9. 2-CTA MMA

When `use_2cta_instrs` is true, the cluster has two CTAs and the tcgen05 MMA spans both. Each CTA holds half of the accumulator and half of the operands. The work tile is the same logical tile for both CTAs; `cta_rank` selects which half each CTA computes. The pair shares TMEM allocation and deallocation barriers. This doubles the effective MMA width without doubling the number of work tiles.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `FlashAttentionForwardSm100` | `flash_fwd_sm100.py` | Tile sizes, head dims, MMA tiler, SMEM/TMEM layouts, warp ids, pipeline stages, register budgets, scheduler class |
| `FwdConfig` | `config.py` | The resolved launch choice (see §01) |
| `SoftmaxSm100` | `softmax.py` | `scale_log2`, `row_max`, `row_sum`, `rescale_threshold`, packed-FP32 helpers |
| `BlockInfo` | `block_info.py` | `tile_m`, `tile_n`, causal/local flags, window sides, split count, packed GQA factor |
| `SeqlenInfoQK` | `seqlen_info.py` | Q/K offsets, padded offsets, sequence lengths, m-block offset, block-index offset, number of N blocks |
| `DescaleTensors` | `flash_fwd_sm100.py` | Optional Q/K/V/P descale factors for FP8 and MXFP8 |
| `OnesSpec`, `OnesMma`, `PvOnes` | `flash_fwd_sm100.py` | The P @ ones MMA used to compute rounded-P row sums in TMEM |
| `BlockScaledSf` | `flash_fwd_sm100.py` | Scale-factor TMEM offsets for MXFP8 |

## Pseudocode

Simplified from `FlashAttentionForwardSm100.kernel` and `mma`:

```python
def kernel(Q, K, V, O, LSE, page_table, cu_q, cu_k, config, ...):
    warp = warp_id()
    tmem = allocate_tmem(config.tmem_cols)
    pipelines = make_pipelines(config)

    if warp == config.mma_warp:
        for work in scheduler:
            m_block, head, batch, split = decode(work)
            seqlen = SeqlenInfoQK.create(batch, ..., cu_q, cu_k)
            block_info = BlockInfo.create(...)
            n_min, n_max = block_info.n_block_range(seqlen, m_block)
            for n_block in reversed(range(n_min, n_max)):
                S_slot = n_block_count & 1 if config.s_ping_pong else q_stage
                wait_kv(n_block)
                qk_mma(Q[q_stage], K[n_block], S=S_slot)
                commit_S(S_slot)
                wait_P(S_slot)
                pv_mma(P=S_slot, V[n_block], O=O_slot)
                commit_O(O_slot)
    elif warp in config.softmax_warps:
        stage = 0 if warp < 4 else 1
        for work in scheduler:
            for n_block in ...:
                wait_S(stage)
                S = tmem_load(S_slot)
                S = apply_score_mod(S)
                S = apply_mask(S, n_block)
                row_max, scale = softmax.update_row_max(S)
                P = exp2(S * scale_log2 - row_max * scale_log2)
                tmem_store(P_slot, P)
                row_sum = row_sum * scale + sum(P)
    elif warp in config.correction_warps:
        for work in scheduler:
            for n_block in ...:
                wait_scale()
                O = tmem_load(O_slot)
                O *= scale
                tmem_store(O_slot, O)
            O, lse = normalize(O, row_sum, row_max)
            store(O, LSE)
    elif warp == config.load_warp:
        for work in scheduler:
            load_Q(Q)
            for n_block in ...:
                load_KV(K, V, n_block, page_table)
    elif warp == config.scheduler_warp:
        for work in scheduler:
            publish(work)
```

Simplified from one softmax step:

```python
def softmax_step(S, is_first):
    row_max_new = max(row_max, rowmax(S))
    if is_first:
        row_max_new = rowmax(S)
        scale = 1.0
    else:
        scale = exp2((row_max - row_max_new) * scale_log2)
        if rescale_threshold > 0 and (row_max - row_max_new) * scale_log2 >= -rescale_threshold:
            row_max_new = row_max          # keep the old max
            scale = 1.0                    # skip the O rescale
    P = exp2(S * scale_log2 - row_max_new * scale_log2)
    row_sum = row_sum * scale + sum(P)
    row_max = row_max_new
    return P, scale
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `tile_m`, `tile_n` | `FwdConfig`, `__init__` | Q and KV block sizes. They set SMEM, TMEM and MMA shapes. |
| `q_stage` | `FwdConfig` | Number of Q buffers, 1 or 2. Two stages let one Q tile overlap with the next. |
| `kv_stage` | `FwdConfig` | Number of K/V ring stages. |
| `s_p_o_stage` | `__init__` | S/P/O pipeline depth; two for S ping-pong. |
| `use_2cta_instrs` | `FwdConfig` | Enables the two-CTA tcgen05 MMA. |
| `use_s_ping_pong` | `FwdConfig` | Alternates the two S slots between softmax groups. |
| `pack_gqa` | `FwdConfig` | Folds query heads into M. |
| `use_tma_o` | `FwdConfig` | TMA store for O; false for ragged varlen stores. |
| `use_clc_scheduler`, `is_static_persistent` | `FwdConfig` | Scheduler family. |
| `mma_pv_is_rs` | `FwdConfig` | Whether PV reads A from registers or shared memory. |
| `intra_wg_overlap` | `FwdConfig` | Overlaps K and V loads inside a warp group. |
| `registers` | `FwdConfig` | `setmaxnreg` budgets for softmax, correction and other warps. |
| `ex2_emu_freq`, `ex2_emu_start_frg` | `FwdConfig` | Replaces some hardware `exp2` calls with an emulation sequence. |
| `FA_DISABLE_2CTA` | `cute/utils.py` | Turns off the 2-CTA heuristic. |
| `FA_DISABLE_S_PING_PONG` | `cute/utils.py` | Turns off S ping-pong. |

## How it connects

- **From §01**: the interface validates tensors, resolves `FwdConfig`, and launches this class. It also allocates split-KV partials and the combine kernel.
- **From §04**: the softmax warps call `SoftmaxSm100`; the mask function comes from `AttentionMask`.
- **From §05**: pipelines and the tile scheduler are the synchronization and work-distribution layer under this kernel.
- **From §06**: TMEM, tcgen05 MMA, TMA and the instruction descriptor are the hardware primitives this kernel drives.
- **From §07**: pack GQA and paged KV change the layouts this kernel loads and stores.
- **To §03**: the forward stores O and LSE; the backward uses both, plus Q, K and V, to recompute P and run the five backward GEMMs.

## Not confirmed

- The exact number of pipeline stages for every config is heuristic. The code derives it from `FwdConfig`; this section describes the roles, not every value.
- We did not run the kernel on SM100 hardware. The warp roles and data paths come from the source; their measured performance does not.
- The hd512 and SwapAB variants are separate classes that reuse parts of this file. Their detailed mainloops are covered only where they differ, in §07.
