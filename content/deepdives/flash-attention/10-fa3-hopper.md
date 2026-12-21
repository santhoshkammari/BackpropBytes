# 10. FA3 on Hopper: warp-specialized WGMMA

> Scope: `hopper/`: `flash_fwd_kernel_sm90.h`, `flash_bwd_kernel_sm90.h`, `mainloop_fwd_sm90_tma_gmma_ws.hpp`, `mainloop_bwd_sm90_tma_gmma_ws.hpp`, `epilogue_fwd.hpp`, `epilogue_bwd.hpp`, `tile_scheduler.hpp`, `sm90_pipeline_no_cluster.hpp`, `named_barrier.hpp`, `flash_api.cpp`, `flash_attn_interface.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    API["flash_attn_interface.py<br/>flash_attn_3._C"] --> CPP["flash_api.cpp<br/>Flash_fwd_params / Flash_bwd_params"]
    CPP --> FW["FlashAttnFwdSm90<br/>flash_fwd_kernel_sm90.h"]
    CPP --> BW["FlashAttnBwdSm90<br/>flash_bwd_kernel_sm90.h"]
    FW --> MLF["CollectiveMainloopFwdSm90"]
    FW --> EPF["CollectiveEpilogueFwd"]
    BW --> MLB["CollectiveMainloopBwdSm90"]
    BW --> EPB["CollectiveEpilogueBwd<br/>or CollectiveEpilogueBwdGQA"]
    FW --> TS["TileScheduler"]
    BW --> TS
    MLF --> NB["named barriers + TMA pipelines"]
    MLB --> NB
    NB --> WG["WGMMA warp groups"]
```

FA3 is the Hopper generation of the same idea as FA4, in C++ with CUTLASS 3.x: a mainloop collective, an epilogue collective, a tile scheduler, and warp groups that synchronize through named barriers and TMA pipelines.

## What this part does

The Hopper path is the FA3 implementation: forward and backward attention for SM90, with FP8, paged KV, split-KV, GQA packing, softcap and local attention. It is selected by the FA3 Python front end (`hopper/flash_attn_interface.py`, §01), and it is a C++ extension (`flash_attn_3._C`), not a CuTe DSL module.

The Hopper hardware it is built for:

- **WGMMA**: warp-group matrix multiply on SM90, asynchronous, with A and B operands from shared memory (SS) or A from registers (RS).
- **TMA**: hardware tensor copies, as on Blackwell.
- **Clusters**: CTA groups sharing distributed shared memory (DSMEM).
- **mbarrier pipelines**: the same producer/consumer rings as FA4.

"WS" in every mainloop filename means warp-specialized.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_api.cpp` | 1,772 | The C++ entry points, parameter marshalling, dispatch |
| `flash_api_stable.cpp` | 1,991 | The stable-ABI variant of the same |
| `flash_fwd_kernel_sm90.h` | 458 | `FlashAttnFwdSm90`: mainloop + epilogue + scheduler |
| `flash_bwd_kernel_sm90.h` | 282 | `FlashAttnBwdSm90` |
| `mainloop_fwd_sm90_tma_gmma_ws.hpp` | 1,751 | `CollectiveMainloopFwdSm90` |
| `mainloop_bwd_sm90_tma_gmma_ws.hpp` | 1,059 | `CollectiveMainloopBwdSm90` |
| `epilogue_fwd.hpp` | 485 | `CollectiveEpilogueFwd` |
| `epilogue_bwd.hpp` | 536 | `CollectiveEpilogueBwd`, `CollectiveEpilogueBwdGQA` |
| `tile_scheduler.hpp` | 817 | `SingleTileScheduler`, `StaticPersistentTileScheduler`, `DynamicPersistentTileScheduler`, `SingleTileBwdLPTScheduler`, `VarlenDynamicPersistentTileScheduler` |
| `sm90_pipeline_no_cluster.hpp` | 99 | `PipelineTmaAsyncNoCluster` |
| `named_barrier.hpp` | 72 | `named_barrier_sync/arrive` and the barrier enums |
| `flash_fwd_launch_template.h`, `flash_bwd_launch_template.h` | 226, 388 | Kernel launch, tile selection, dispatch |
| `heuristics.h`, `tile_size.h` | 59, 79 | Tile choice |
| `softmax.h`, `mask.h`, `paged_kv.h`, `pack_gqa.h`, `rotary.h`, `seqlen.h`, `utils.h` | 170, 166, 354, 255, 489, 95, 668 | The shared pieces, parallel to FA4's Python modules |
| `generate_kernels.py`, `instantiations/` | — | Generated per-shape instantiations |
| `setup.py` | — | The `flash_attn_3` build |

## How it works, step by step

### 1. The three layers

Every Hopper kernel is the same composition:

```text
FlashAttn{Fwd,Bwd}Sm90<CollectiveMainloop, CollectiveEpilogue, TileScheduler>
```

- The **mainloop** owns the K/V (forward) or Q/dO (backward) pipeline, the MMAs, and the softmax.
- The **epilogue** owns the output pipeline and the stores (O and LSE; dQ, dK, dV).
- The **scheduler** decides which tile runs on which CTA.

`flash_fwd_kernel_sm90.h` and `flash_bwd_kernel_sm90.h` are the small glue that instantiates this composition and runs the warp roles.

### 2. Warp specialization

The forward mainloop declares `NumMmaWarpGroups` from the MMA thread count, asserted to be 1, 2 or 3. A separate producer warp (or warp group) issues the TMA loads. The `ws` design means:

- The producer waits on an empty barrier and issues TMA.
- Each MMA warp group waits on a full barrier, runs WGMMA on QK, does the softmax in registers, optionally writes P to shared memory, runs WGMMA on PV, and arrives on the next empty barrier.
- With more than one MMA warp group, the groups ping-pong over the same KV stages. `UseSchedulerBarrier` controls whether they coordinate through the `WarpSchedulerWG1/2/3` named barriers:

```text
UseSchedulerBarrier = IntraWGOverlap ? (NumMmaWarpGroups >= 2) && (not FP8 ? kHeadDim <= 128 : kHeadDim >= 128)
                                     : NumMmaWarpGroups == 2
```

The named barrier enums show the protocol directly. Forward: `QueryEmpty`, `WarpSchedulerWG1/2/3`, `AppendKV`, `QueryRotated`, `PFull`, `PEmpty`. Backward: `KVEmpty`, `PdS`, `dQEmptyWG1/2/3`, `dQFullWG1/2/3`.

### 3. The pipelines

The TMA pipelines are CUTLASS `PipelineTmaAsync`, with one local fix. `sm90_pipeline_no_cluster.hpp` reimplements the pre-3.6 behavior, and its header comment gives the reason: as of CUTLASS v3.6.0, when `size(ClusterShape) == 1`, every thread signals the barrier on `consumer_release`, which caused a performance regression in the FA3 forward, especially hdim 128 causal. `PipelineTmaAsyncNoCluster` keeps the older behavior where 1 of 128 threads signals, under the assumption that `num_consumers % NumThreadsPerWarpGroup == 0`.

This is a useful pattern to notice: the repo does not hesitate to fork a CUTLASS primitive when a version changes behavior under it.

### 4. Forward mainloop

`CollectiveMainloopFwdSm90` is templated on stages, cluster shape, tile shape, head dims, element types, architecture, and a long list of booleans: `Is_causal`, `Is_local`, `Has_softcap`, `Varlen`, `PagedKVNonTMA`, `AppendKV`, `HasQv`, `MmaPV_is_RS`, `IntraWGOverlap`, `PackGQA`, `Split`, `V_colmajor`.

Its `load` method handles Q and KV. Q goes through TMA or `cp.async`; K and V go through TMA into a multi-stage ring, or through `PagedKVManager` for paged KV. The method shows the producer election pattern:

```cpp
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
bool should_load_KV = !Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && elect_one_sync());
```

Its `mma` method does the QK WGMMA, the softmax with `flash::Softmax` (the same log2 math as §04), the mask with `flash::Mask`, the optional P write to SMEM, and the PV WGMMA. `IntraWGOverlap` controls whether K and V loads overlap inside the warp group.

Rotary embeddings are applied in the mainloop (`Rotary<kBlockM, kHeadDim, NumMmaThreadsQK, Element, FixedPosition>`), with a `QueryRotated` barrier so the MMA does not read Q while it is being rotated.

### 5. Backward mainloop

`CollectiveMainloopBwdSm90` is templated on `NumMmaWarpGroups`, and on three atom layouts that partition the warp groups across the five GEMMs:

| Parameter | GEMM it lays out |
|---|---|
| `AtomLayoutMSdP` | S = K Qᵀ and dP = V dOᵀ |
| `AtomLayoutNdKV` | dK = dSᵀ Q and dV = Pᵀ dO |
| `AtomLayoutMdQ` | dQ = dS K |

This is the Hopper answer to the FA4 backward question of where each GEMM runs: instead of fixed warp roles, the warp groups are divided by layout parameters, and the RS (register-source) variants are chosen from the same parameters:

```text
Mma_dKV_is_RS = AtomLayoutMSdP == 1 and AtomLayoutNdKV == NumMmaWarpGroups and SdP_swapAB and not dKV_swapAB
Mma_dQ_is_RS  = AtomLayoutMSdP == NumMmaWarpGroups and AtomLayoutMdQ == NumMmaWarpGroups and not SdP_swapAB and not dQ_swapAB
```

`Mma_dP_is_RS` requires `SdP_swapAB` (asserted). The `SdP_swapAB`, `dKV_swapAB` and `dQ_swapAB` flags decide whether a GEMM swaps its A and B operands, which changes the atom layout and whether an operand can come from registers.

The backward pipeline has more stages than the forward because it has more operands: `Stages`, `Stages_dO`, `Stages_dS`. dQ is accumulated into global memory (`gdQaccum`) and reduced with a bulk reduce (`copy_sm90_bulk_reduce.hpp`), guarded by the `dQEmpty/dQFull` barriers. A `Deterministic` template flag exists, and an assertion says it is not supported with `Slice_dQKV_Mma`.

### 6. Epilogues

`CollectiveEpilogueFwd` stores O and LSE. `CollectiveEpilogueBwd` stores dQ, dK and dV; `CollectiveEpilogueBwdGQA` is the GQA variant that accumulates dK/dV across the query heads of a KV head. TMA stores are waited on with `tma_store_wait<...>` before the buffers are reused.

### 7. The scheduler

`tile_scheduler.hpp` has the Hopper versions of the schedulers in §05:

| Class | Strategy |
|---|---|
| `SingleTileScheduler` | One tile per CTA. |
| `StaticPersistentTileScheduler` | Fixed-stride persistent loop. |
| `DynamicPersistentTileScheduler` | Dynamic persistent. |
| `SingleTileBwdLPTScheduler` | Longest-processing-time for the backward. |
| `VarlenDynamicPersistentTileScheduler` | Varlen dynamic persistent. |

The names and the LPT idea match FA4, which is a sign that the same scheduling problems reappear on every architecture.

### 8. Interface and build

`flash_attn_interface.py` imports `flash_attn_3._C` and exposes `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_with_kvcache` and the packed variants. When `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, it uses the Triton AMD path instead of the CUDA extension. `flash_api.cpp` marshals the Python arguments into the parameter structs; `flash_api_stable.cpp` is the version built against the stable ABI. `generate_kernels.py` plus `instantiations/` do the same template-instantiation job as FA2's generator (§09), and `setup.py` builds the extension.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `Flash_fwd_params`, `Flash_bwd_params` | `flash.h` | Pointers, strides, scale, window, dropout, ALiBi, split fields, accumulation buffers |
| `CollectiveMainloopFwdSm90` | `mainloop_fwd_sm90_tma_gmma_ws.hpp` | Stages, tile shapes, MMAs, SMEM layouts, pipeline types |
| `CollectiveMainloopBwdSm90` | `mainloop_bwd_sm90_tma_gmma_ws.hpp` | The above plus the atom layouts and dQ accumulation pipeline |
| `CollectiveEpilogueFwd` / `CollectiveEpilogueBwd` | `epilogue_*.hpp` | Output SMEM layouts, TMA atoms, store paths |
| `FwdNamedBarriers`, `BwdNamedBarriers` | `named_barrier.hpp` | The inter-warp protocol |
| `PipelineTmaAsyncNoCluster` | `sm90_pipeline_no_cluster.hpp` | TMA pipeline with single-thread release |

## Pseudocode

Simplified from the forward mainloop:

```cpp
warpgroup wg = warpgroup_id()
if (is_producer_warp) {
    for each n_block:
        pipeline_k.producer_acquire(); tma_load(K); pipeline_k.producer_commit();
        pipeline_v.producer_acquire(); tma_load(V); pipeline_v.producer_commit();
} else {
    for each n_block:
        pipeline_k.consumer_wait();
        wgmma_qk(Q, K, acc_S);
        softmax_rescale_o(acc_S, acc_O, scale_log2);
        apply_mask(acc_S);
        if (!MmaPV_is_RS) { write_P_to_smem(acc_S); arrive(PFull); }
        pipeline_v.consumer_wait();
        wgmma_pv(P, V, acc_O);
        pipeline_k.consumer_release();
    normalize_softmax_lse(acc_O);
    epilogue.store(acc_O, lse);
}
```

Simplified from the backward mainloop's GEMM order:

```cpp
for each m_block of the KV block:
    S  = wgmma(K, Q);          P = exp2(S*scale_log2 - LSE)
    dP = wgmma(V, dO)
    dS = P * (dP - D)
    dV += wgmma(P.T, dO)
    dK += wgmma(dS.T, Q)
    dQaccum += wgmma(dS, K)     // bulk reduce into gmem
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `Stages`, `Stages_dO`, `Stages_dS` | mainloop template | Pipeline depths. |
| `NumMmaWarpGroups` | backward mainloop | 1-3 warp groups for the MMAs. |
| `AtomLayoutMSdP`, `AtomLayoutNdKV`, `AtomLayoutMdQ` | backward mainloop | How warp groups split the five GEMMs. |
| `SdP_swapAB`, `dKV_swapAB`, `dQ_swapAB` | backward mainloop | Operand order per GEMM. |
| `MmaPV_is_RS`, `Mma_dP_is_RS` | mainloop | Operand from registers vs shared memory. |
| `IntraWGOverlap` | forward mainloop | Overlap K and V loads inside a warp group. |
| `PackGQA`, `V_colmajor`, `PagedKVNonTMA`, `AppendKV`, `HasQv` | forward mainloop | Feature switches. |
| `Is_causal`, `Is_local`, `Has_softcap` | mainloop | Mask and scale switches. |
| `Deterministic` | backward | Fixed dQ accumulation order. |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | `flash_attn_interface.py` | Use the Triton AMD path. |

## How it connects

- **From §01**: the FA3 front end is a separate Python module that loads `flash_attn_3._C`.
- **From §03 and §04**: the Hopper backward runs the same five GEMMs and the same log2 softmax as FA4, in a different language.
- **From §05**: the scheduler classes are the Hopper twins of the FA4 ones.
- **From §06**: Hopper has WGMMA and TMA but no TMEM; the accumulator lives in registers, which is why the RS/SS operand choice matters so much here.
- **From §09**: FA2 still covers SM80; FA3 replaces it on SM90.

## Not confirmed

- The full template instantiation set for a given build is decided by `generate_kernels.py` and `setup.py`; we did not build it.
- The exact tile heuristic per head dim lives in `heuristics.h` and `tile_size.h`; this section describes the mechanism.
- No Hopper kernel was run.
