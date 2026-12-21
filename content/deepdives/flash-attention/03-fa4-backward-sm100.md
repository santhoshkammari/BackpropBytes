# 03. The backward pass: five GEMMs, three kernels

> Scope: `flash_attn/cute/flash_bwd.py` (shared backward base and the SM80 backward), `flash_attn/cute/flash_bwd_sm100.py` (the SM100/SM110 backward), `flash_attn/cute/flash_bwd_preprocess.py`, `flash_attn/cute/flash_bwd_postprocess.py`, `flash_attn/cute/bwd_accum_tile.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    A["dO, O, LSE"] --> P0["preprocess kernel"]
    L["dLSE (optional)"] --> P0
    P0 --> D["D = rowsum(dO * O), minus dLSE if LSE is differentiable"]
    P0 --> L2["LSE in log2 space"]
    D --> M["main backward kernel"]
    L2 --> M
    Q["Q, K, V"] --> M
    dO2["dO"] --> M
    M --> S["S = K Qᵀ (recomputed)"]
    S --> P["P = exp2(S*scale_log2 - LSE)"]
    P --> dV["dV = Pᵀ dO"]
    P --> dS["dS = P * (dP - D)"]
    dP["dP = V dOᵀ"] --> dS
    dS --> dK["dK = dSᵀ Q"]
    dS --> dQa["dQaccum += dS K (fp32, atomics)"]
    dV --> E1["epilogue dKV"]
    dK --> E1
    dQa --> P1["postprocess kernel"]
    E1 --> P1
    P1 --> OUT["dQ, dK, dV in output dtype"]
```

The backward is three kernels, not one: a preprocess that folds O and dO into one row vector, the main kernel that recomputes the score tile and runs five GEMMs, and a postprocess that converts FP32 accumulations into the output gradients.

## What this part does

The forward computes `O = softmax(S) V` and saves O and LSE. The backward receives `dO` and `dLSE` and must return `dQ`, `dK`, `dV` (plus `dQv` and a sink gradient in the MLA and sink cases). It never saves P; it recomputes S from Q and K and rebuilds P from LSE.

The math the code implements:

```text
D_i  = sum_j dO_ij * O_ij                    # row vector, one per query row
D'_i = D_i - dLSE_i                          # only when dLSE is supplied
P_ij = exp(S_ij - LSE_i)
dP_ij = sum_d dO_id * V_jd
dS_ij = P_ij * (dP_ij - D'_i)
dV_jd = sum_i P_ij * dO_id
dK_jd = sum_i dS_ij * Q_id
dQ_id = sum_j dS_ij * K_jd
```

The preprocess file states the `dLSE` trick in its header comment: since `dLSE_i/dS_ij = P_ij`, the extra term `dLSE_i * P_ij` is absorbed by replacing `D` with `D - dLSE`, so the main kernel does not change.

What goes in: Q, K, V, O, dO, LSE, dPsum (from preprocess), optional dLSE, page table, `cu_seqlens`, block-sparse metadata, and a `BwdConfig`.

What comes out: dQ, dK, dV, optional dQv and dsink.

## File map

| Path | What it does |
|---|---|
| `flash_attn/cute/flash_bwd.py` | `FlashAttentionBackwardBase`: shared layouts, mask and stats helpers, and `FlashAttentionBackwardSm80`. |
| `flash_attn/cute/flash_bwd_sm100.py` | `FlashAttentionBackwardSm100`: warp roles, five MMAs, CTA schedules, dS exchange, dQ accumulation, dKV epilogue. About 5,900 lines. |
| `flash_attn/cute/flash_bwd_sm90.py` | SM90 backward, a sibling of the SM100 file. |
| `flash_attn/cute/flash_bwd_sm120.py` | SM120 backward. |
| `flash_attn/cute/flash_bwd_preprocess.py` | `FlashAttentionBackwardPreprocess`: computes `dPsum = rowsum(dO * O)` minus dLSE, writes LSE in log2, packs GQA stats. |
| `flash_attn/cute/flash_bwd_postprocess.py` | `FlashAttentionBackwardPostprocess`: converts the FP32 dQ (and GQA dK/dV) accumulation tiles to output dtype. Also `DSinkReduceKernel` for learnable sinks. |
| `flash_attn/cute/bwd_accum_tile.py` | `AccumTileOrder` and `accum_tile_layout`: the one description of the FP32 accumulate tile order shared by writer and postprocess. |

## How it works, step by step

### 1. Preprocess: one row vector

`FlashAttentionBackwardPreprocess.kernel` walks the O and dO tiles, multiplies elementwise, and reduces each row to one FP32 value. It writes:

- `dPsum`, the row sums, already reduced by dLSE when the caller passed a dLSE tensor.
- LSE converted to log2 units, so the main kernel can use `exp2`.
- Under GQA packing, the stats in the packed layout (`PackGQA` enum in the file).

It also validates `can_implement(dtype, head_dim, tile_m, num_threads)` before launching.

### 2. The main kernel's tile orientation

The forward walks Q blocks outer and KV blocks inner. The backward does the opposite: one KV block is fixed, and it walks Q blocks. That is what makes dK and dV accumulators reusable per KV block, while dQ is accumulated across KV blocks.

`FlashAttentionBackwardSm100._work_tile` maps a scheduler work item to `(m_block, head, batch, split)` and the helper functions above the class define the head arithmetic:

- `work_kv_block(work_n, cta_rank, cta_group_size)` applies the CTA rank to the KV block index.
- `bwd_kv_head(head_idx, kv_group, head_loop)` maps a scheduler head to its KV head.
- `bwd_kv_group_pos` gives the position among the KV head's tiles, which fixes the deterministic dK/dV accumulation order in the GQA postprocess.
- `bwd_scratch_head` and `bwd_fold_trip` map sub-group and m_block for the head loop.

### 3. The five GEMMs

The MMA warp issues, in an order set by the schedule:

| GEMM | Shapes | What it produces |
|---|---|---|
| `S = K Qᵀ` | `(cta_group_size*tile_n, tile_m, tile_hdim)` | Recomputed scores, in TMEM. |
| `dP = V dOᵀ` | `(cta_group_size*tile_n, tile_m, tile_hdimv)` | `dP`, in TMEM. |
| `dV = Pᵀ dO` | `(cta_group_size*tile_n, tile_hdimv, tile_m)` | `dV`, accumulated over Q blocks. |
| `dK = dSᵀ Q` | `(cta_group_size*tile_n, tile_hdim, tile_m)` | `dK`, accumulated over Q blocks. |
| `dQ = dS K` | `(tile_m, tile_hdim, cta_group_size*tile_n)` | `dQ`, accumulated over KV blocks. |

Each has its own `thr_mma` (`thr_mma_S`, `thr_mma_dP`, `thr_mma_dV`, `thr_mma_dK`, `thr_mma_dQ`) and its own TMEM accumulator (`tStS`, `tdPtdP`, `tdVtdV`, `tdKtdK`, `tdQtdQ`). TMEM columns are budgeted per accumulator (`tmem_cols_dP`, `tmem_cols_dV`, `tmem_cols_dK`, `tmem_cols_dQ`, and `tmem_cols_dS` which is zero when the M=64 layout reuses dP's space).

The compute warps do the elementwise work between GEMMs: rebuild P from S and LSE, form dS from dP, P and D, convert to the operand dtype, and stage dS where the dK and dQ MMAs read it.

### 4. Where P and dS live

This is the main layout decision of the file:

- **Default (M=128 per CTA):** P and dS live in TMEM. dS is read by the dK MMA from TMEM (`tdKrdS = tiled_mma_dK.make_fragment_A(tdS)`), and the dQ MMA reads it from shared memory after a register-to-shared copy.
- **`acc_m64` (2-CTA, 64-row KV tile):** the pair MMA has M=128, each TMEM lane holds half a row, every accumulator takes N/2 columns, and P/dS are staged in SMEM as the A operands of dV/dK. `split_P_dS` decides whether P and dS are split across warp groups for the copies.
- **`use_smem_dS_for_mma_dK`:** forces the dK MMA to read dS from SMEM.

`_check_dS_exchange_layouts` verifies that the half of dS a peer CTA needs for its dQ MMA is a contiguous block of `sdS_dK` in exactly the peer's A-operand layout.

### 5. Warp roles

`_setup_attributes` assigns:

| Warp ids | Role |
|---|---|
| 0-3 | Reduce: copy TMEM accumulators out, and run the dQ reduce / epilogue |
| 4-11 | Compute: rebuild P, form dS, convert, stage |
| 12 | MMA: issue the five GEMMs |
| 13 | Load: TMA for Q, dO, K, V and transposes |
| 14 | Relay: hand tiles between warp groups |
| 15 | Empty |

The thread count is recomputed from the roles that are enabled (`threads_per_cta = WARP_SIZE * len(enabled warps)`).

### 6. CTA schedules

`CtaSchedule` is an enum with three values, documented in `NOTE [2CTA schedules]`:

| Value | When | What it does |
|---|---|---|
| `ONE_CTA` | `use_2cta_instrs` false | One CTA per work tile, no cross-CTA exchange. |
| `TWO_CTA_PIPELINED` | 2-CTA and `tile_hdim <= 128` | Own `sQt`, `sdOt`, `sdS_xchg` buffers; the MMA warp software-pipelines `S(t+1)` with dK/dP/dQ/dV; dQ overlaps the tail of S in TMEM. |
| `TWO_CTA_SERIAL` | 2-CTA and `tile_hdim` in (192, 256) | Qt and dOt alias Q and dO; `sdS_xchg` aliases `sdQaccum`; the MMAs run serially; dP overlaps the tail of S. |

The file's comments give the reasons: hdim 192 and 256 need the serial schedule's SMEM aliasing to fit, and hdim 256 additionally needs `acc_m64`. An assertion enforces `hdim 256 → acc_m64 and TWO_CTA_SERIAL`.

### 7. dQ accumulation and postprocess

dQ is not accumulated in TMEM across KV blocks. Each KV block writes its contribution to a flat FP32 buffer (`dQaccum`) with bulk reduce-adds, guarded by dQ semaphores (`_dq_semaphore_lock_value`, `dQacc_reduce`). The order in which the epilogue streams the tile out of TMEM is described by `AccumTileOrder`:

| Order | Shape it describes |
|---|---|
| `TMEM_FRAG_1CTA` | 32x32b fragment order of a 128-lane accumulator whose lane is the row: 4-column vectors of every row, then the next 4 columns. |
| `TMEM_FRAG_2CTA` | The 2-SM MMA splits 128 rows across the CTA pair; the 4-column vectors of the two 64-row halves interleave. |
| `ROW_MAJOR` | A plain (rows, hdim) block. |

`FlashAttentionBackwardPostprocess` reads `dQaccum` through `accum_tile_layout(order, rows, hdim)` and converts to the output dtype. Under GQA it also converts the dK/dV accumulation, in the deterministic order given by `bwd_kv_group_pos`. The order is part of the postprocess's compile key.

`DSinkReduceKernel` handles the learnable-sink gradient: `dsink_row_term(sink_val, lse_val, dpsum_val)` computes each row's term, `block_sum` reduces it across threads.

### 8. Determinism

The `deterministic` flag reaches the backward through autograd. When it is set, dQ accumulation avoids the nondeterministic atomic order (the semaphore path serializes the reduce-adds), and the GQA dK/dV postprocess uses a fixed accumulation order. The source comment says the deterministic path is slower.

### 9. Head loop

For GQA, a KV head serves `kv_group = qhead_per_kvhead` query heads. `head_loop` makes one scheduler work item cover all of them: `bwd_fold_trip(iter_idx, n_m_blocks, head_loop)` walks the `n_m_blocks` Q blocks of each sub-group in sub-group order. Without the head loop, each query head is a separate tile and the KV gradients accumulate across tiles instead.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `FlashAttentionBackwardSm100` | `flash_bwd_sm100.py` | Tile sizes, head dims, five MMA tilers, TMEM offsets, SMEM storage, warp ids, `cta_schedule`, `acc_m64`, `split_P_dS`, `has_sdS_xchg`, accumulator orders |
| `BwdConfig` | `config.py` | `tile_m`, `tile_n`, Q/dO/P-dS stages, three SwapAB flags, MMA atom layouts, thread count, `dQ_single_wg`, `V_in_regs`, `cluster_size`, `spt`, `pack_factor`, `head_loop`, `fold_LSE_dPsum`, `registers` |
| `CtaSchedule` | `flash_bwd_sm100.py` | `ONE_CTA`, `TWO_CTA_PIPELINED`, `TWO_CTA_SERIAL` |
| `QSideLoaders` | `flash_bwd_sm100.py` | `load_Q`, `load_dO`, `load_dOt`, `load_Qt`, `gLSE`, `gdPsum` |
| `AccumTileOrder` | `bwd_accum_tile.py` | `TMEM_FRAG_1CTA`, `TMEM_FRAG_2CTA`, `ROW_MAJOR` |
| `LearnableSinkBwdTensors` | `flash_bwd_postprocess.py` | The sink gradient reduce inputs |

## Pseudocode

Simplified from `_flash_attn_bwd` and the SM100 kernel:

```python
def flash_attn_bwd(q, k, v, out, dout, lse, dlse=None, ...):
    # 1. preprocess
    dPsum = rowsum(dout * out) - dlse if dlse is not None else rowsum(dout * out)
    lse_log2 = lse * log2(e)
    # 2. main kernel, one KV block per CTA
    dQaccum = zeros(q.shape, float32)
    dKaccum, dVaccum = zeros_like_kv, zeros_like_kv
    for kv_block in work_tiles:
        dK = 0; dV = 0
        for m_block in q_blocks(kv_block):
            S = K[kv_block] @ Q[m_block].T                 # GEMM 1
            P = exp2(S * scale_log2 - lse_log2[m_block])
            dP = V[kv_block] @ dO[m_block].T               # GEMM 2
            dS = P * (dP - dPsum[m_block])
            dV += P.T @ dO[m_block]                        # GEMM 3
            dK += dS.T @ Q[m_block]                        # GEMM 4
            dQaccum[m_block] += dS @ K[kv_block]           # GEMM 5, fp32 reduce-add
        store(dK, dV)                                     # epilogue, or accumulate for GQA
    # 3. postprocess
    dQ = cast(dQaccum, q.dtype)
    dK, dV = cast_gqa_accum(dKaccum, dVaccum, deterministic_order)
    return dQ, dK, dV
```

Simplified from the compute warp's inner step:

```python
def compute_step(S_tmem, dP_tmem, D, lse):
    S = tmem_load(S_tmem)
    P = exp2(S * scale_log2 - lse)
    dP = tmem_load(dP_tmem)
    dS = P * (dP - D)
    dS_operand = convert(dS, operand_dtype)
    if acc_m64:
        smem_store(sdS_dK, dS_operand)      # dK reads A from SMEM
        smem_store(sP, convert(P, operand_dtype))
    else:
        tmem_store(tdS, dS_operand)         # dK reads A from TMEM
    return dS_operand
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `deterministic` | public API, autograd, backward | Fixed accumulation order for dQ and GQA dK/dV; slower. |
| `V_in_regs` | `_flash_attn_bwd` | The only legacy flag still read: requests V in registers on SM90. |
| `dQ_single_wg` | `BwdConfig` | One warp group does the dQ reduce instead of several. |
| `cluster_size`, `spt` | `BwdConfig` | Cluster width and tiles per CTA for the scheduler. |
| `pack_factor`, `head_loop` | `BwdConfig` | GQA packing width and whether one tile covers all query heads of a KV head. |
| `fold_LSE_dPsum` | `BwdConfig` | Fold the LSE and dPsum handling into one pass. |
| `SwapAB` flags (three) | `BwdConfig` | Which GEMMs swap the A and B operands, which changes the atom layouts. |
| `registers` | `BwdConfig` | `setmaxnreg` budgets per warp role. |
| `use_2cta_instrs` | derived from `BwdConfig` | Selects one of the three `CtaSchedule` values. |
| `tile_hdim` | `BwdConfig` | hdim 192/256 force `TWO_CTA_SERIAL`; 256 forces `acc_m64`. |

## How it connects

- **From §01**: `FlashAttnFunc.backward` calls `_flash_attn_bwd`, which launches the three kernels. `BwdConfig` comes from `select_bwd_config`.
- **From §02**: the forward's O, LSE and saved tensors are the backward's inputs. The backward recomputes S instead of reading a saved P.
- **From §04**: the backward uses the same mask class and the log2 softmax scaling.
- **From §05**: the backward has its own pipelines (S/P/dP, dS, dKV, dP, dQ, LSE, dPsum) and its own scheduler.
- **From §06**: dQ reduce and dKV epilogue use TMEM loads, bulk reduce-adds, and TMA stores.
- **From §07 and §08**: GQA packing and the MLA backward change the head arithmetic and which GEMMs exist (MLA splits dQ/dQv and has its own dK kernel).

## Not confirmed

- The exact TMEM column budget per configuration depends on `tmem_cols_*` and the M=64 layout; this section gives the formulas' effect, not every value.
- The deterministic path's exact cost was not measured.
- No kernel was run on a GPU. The schedule choices come from the assertions and comments in the source.
