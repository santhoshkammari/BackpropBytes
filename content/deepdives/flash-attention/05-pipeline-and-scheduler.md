# 05. Pipelines and the tile scheduler

> Scope: `flash_attn/cute/pipeline.py`, `flash_attn/cute/tile_scheduler.py`, `flash_attn/cute/prepare_scheduler.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    subgraph P["Pipeline: one mbarrier ring per buffer"]
        PR["producer: acquire slot"] --> PC["producer: commit (full)"]
        PC --> CW["consumer: wait (full)"]
        CW --> CR["consumer: release (empty)"]
        CR --> PR
    end
    subgraph S["Scheduler: who runs which tile"]
        ST["SingleTileScheduler<br/>one tile per CTA"] 
        SP["StaticPersistentTileScheduler<br/>fixed stride loop"]
        LP["SingleTileLPTScheduler<br/>longest-processing-time order"]
        CL["CLC hardware scheduler<br/>cluster launch control"]
        VL["SingleTileVarlenScheduler<br/>cu_seqlens decode"]
        DP["DynamicPersistentVarlenScheduler<br/>dynamic persistent varlen"]
        PS["FlashPrepareScheduler<br/>host-side metadata"]
    end
    PS --> VL
    PS --> DP
    LP --> CL
    S --> K["kernel warps"]
    P --> K
```

Two independent mechanisms: a pipeline is a ring of buffers with mbarriers that keeps producer and consumer warps apart; a scheduler decides which work tile each CTA gets, and whether that decision is static, dynamic, or made by hardware.

## What this part does

- **`pipeline.py`** wraps the CUTLASS pipeline primitives so the kernel can talk in `(index, phase)` instead of constructing a `PipelineState` object at every call site. It also defines `NamedBarrier` and the MLIR value plumbing the CuTe DSL needs.
- **`tile_scheduler.py`** holds every scheduler class. It turns the global problem size into `WorkTileInfo` records: `(tile_idx, split_idx, is_valid)`, which the kernel turns into `(m_block, head, batch, split)`.
- **`prepare_scheduler.py`** is a small GPU kernel that runs before the main kernel when the varlen or split-KV scheduler needs metadata it cannot compute cheaply on the host.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_attn/cute/pipeline.py` | 413 | `PipelineAsync`, `PipelineCpAsync`, `PipelineTmaAsync`, `PipelineTmaUmma`, `PipelineUmmaAsync`, `PipelineAsyncUmma`, `NamedBarrier`, `PipelineStateSimple` |
| `flash_attn/cute/tile_scheduler.py` | 1,753 | All scheduler classes and the `WorkTileInfo` record |
| `flash_attn/cute/prepare_scheduler.py` | 438 | `FlashPrepareScheduler`, `SchedulerMetadataTensorsTorch`, `num_splits_for_sequence` |

## How it works, step by step

### 1. What a pipeline is

A pipeline is a fixed number of buffers (`stages`) and one mbarrier per buffer per direction. A producer must wait until a slot is empty, fill it, and signal full. A consumer must wait until it is full, read it, and signal empty. Each mbarrier has a phase bit that flips every time it completes, so `(index, phase)` fully identifies the state of a slot.

`PipelineStateSimple` stores exactly that: `stages`, `index`, `phase`, with `advance()` moving to the next slot and flipping the phase on wrap. `make_pipeline_state(type, stages)` builds the right state class for a pipeline user type.

### 2. The index/phase shortcuts

`_PipelineIndexPhaseMixin` adds four methods to every pipeline class:

| Method | Meaning |
|---|---|
| `producer_acquire_w_index_phase(index, phase)` | Wait for slot `index` to be empty at `phase`. |
| `producer_commit_w_index(index)` | Signal slot `index` full. |
| `consumer_wait_w_index_phase(index, phase)` | Wait for slot `index` to be full at `phase`. |
| `consumer_release_w_index(index)` | Signal slot `index` empty. |

The kernel computes `index` and `phase` directly from a loop counter (`index = count % stages`, `phase = (count // stages) & 1`), which is cheaper than carrying a state object through every warp. The S ping-pong in the forward uses exactly this: `pv_phase = (pv_count >> 1) & 1`, as seen in `mma_ping_pong_pv`.

### 3. The pipeline classes

| Class | Base primitive | Used for |
|---|---|---|
| `PipelineAsync` | `PipelineAsync` | General mbarrier producer/consumer between warp groups. |
| `PipelineCpAsync` | `PipelineCpAsync` | `cp.async` copies. |
| `PipelineTmaAsync` | `PipelineTmaAsync` | TMA loads with transaction bytes. |
| `PipelineTmaUmma` | `PipelineTmaUmma` | TMA producer feeding a tcgen05 (UMMA) consumer. |
| `PipelineUmmaAsync` | `PipelineUmmaAsync` | tcgen05 MMA as producer. |
| `PipelineAsyncUmma` | `PipelineAsyncUmma` | Generic producer feeding tcgen05. |

`NamedBarrier` is the non-pipeline synchronization: a named hardware barrier with `arrive_and_wait_unaligned`, `arrive_w_index`, and `arrive_and_wait_w_index`. It is used where warps need to meet once, not in a ring.

The `_override_create` helper replaces the `create` classmethod on a subclass with one that returns the subclass, so a pipeline can be specialized without copying its constructor.

### 4. What the scheduler produces

`WorkTileInfo` extends the CUTLASS record with `__new_from_mlir_values__`, so it can cross the Python/MLIR boundary in the CuTe DSL. Its fields are:

- `tile_idx`: index into the flattened work grid.
- `split_idx`: which KV split, for split-KV.
- `is_valid`: false when a persistent CTA has run out of work.

The kernel decodes it into `(m_block, head, batch, split)` using `FastDivmodDivisorV2` values precomputed on the host.

### 5. The scheduler classes

| Class | Strategy | Use |
|---|---|---|
| `SingleTileScheduler` | One work tile per CTA, grid sized to the problem. | The simple path. |
| `StaticPersistentTileScheduler` | CTAs loop with a fixed stride over the flattened grid. | Persistent kernel without dynamic decisions. |
| `SingleTileLPTScheduler` | Longest-processing-time-first order, optionally with CLC. | Load balance when tiles cost different amounts (causal triangles, varlen). |
| `SingleTileLPTBwdScheduler` | The backward variant of LPT. | Backward work tiles. |
| `SingleTileVarlenScheduler` | Decodes `cu_seqlens` into tiles for a packed batch. | Varlen forward. |
| `DynamicPersistentVarlenScheduler` | Persistent CTAs claim varlen tiles dynamically. | Varlen when tile cost varies a lot. |

`SchedulingMode` names the families: `NONE`, `STATIC`, `DYNAMIC`, `CLC`.

LPT is the interesting one. In causal attention a tile near the diagonal sees many KV blocks and a tile far above it sees few, so equal-sized tiles do unequal work. LPT assigns the heaviest tiles first so the tail is short. With CLC (`ClcDynamicPersistentTileScheduler` from CUTLASS), the hardware hands tiles to clusters as they finish, and the software no longer decides the order at all. `SingleTileLPTScheduler` has both `_static_coords` and `clc_work_to_coords`, and picks between them based on its parameters.

### 6. Scheduler state and the CLC pipeline

`SchedulerState` is the runtime state shared by the CLC and dynamic persistent schedulers: the async pipeline plus its consumer and producer states. `create_clc` and `create_dynamic_persistent` build the concrete `ClcSchedulerState` or `DynamicPersistentSchedulerState`. `DynamicPersistentSchedulerState.write_work_info(block, head, batch, split)` is how a producer publishes a claimed tile to the consumers.

This is the same mbarrier pattern as the data pipelines, applied to work assignment: a scheduler warp or the hardware claims a tile and publishes it; the compute warps consume it.

### 7. Varlen decode

`VarlenDecoder` is the host/device-side table for a packed batch. `create` precomputes, for each batch entry, the start of its Q blocks and its split count. `_num_m_blocks(lane, bidb_start)` and `_num_splits(lane, bidb_start)` answer questions per lane, and `decode(work_idx)` maps a flat work index to `(m_block, head, batch, split)`. It is 1,753 lines of scheduler file, and most of it is this kind of index arithmetic.

### 8. Preparing the metadata

`FlashPrepareScheduler` is a GPU kernel launched before the main one. `SchedulerMetadataTensorsTorch` is its output:

| Field | Meaning |
|---|---|
| Per-batch split counts | How many KV splits each batch sequence gets. |
| L2 head counts | How many heads fit in the L2-friendly working set. |
| Tile-count semaphore | A counter used by the dynamic persistent scheduler to claim tiles. |
| Block-to-batch lookup | Given a global block index, which batch it belongs to. |

The kernel's helpers are `get_num_m_blocks_and_seqlen`, `get_num_n_blocks`, `get_num_nheads_in_l2`. `num_splits_for_sequence` heuristics the split count from the sequence length and the SM count.

Why a GPU kernel instead of host code? The metadata depends on the actual `cu_seqlens`, which lives on the device, and copying it to the host would synchronize.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `PipelineStateSimple` | `pipeline.py` | `stages`, `index`, `phase` |
| `NamedBarrier` | `pipeline.py` | Barrier id, arrive/wait methods |
| `WorkTileInfo` | `tile_scheduler.py` | `tile_idx`, `split_idx`, `is_valid` |
| `TileSchedulerArguments` | `tile_scheduler.py` | Problem shape, tile shape, cluster shape, split count, batch/head metadata |
| `SchedulerState` | `tile_scheduler.py` | Pipeline, consumer state, producer state |
| `DynamicPersistentSchedulerState` | `tile_scheduler.py` | The above plus `write_work_info` |
| `VarlenDecoder` | `tile_scheduler.py` | Per-batch Q block starts and split counts |
| `SchedulerMetadataTensorsTorch` | `prepare_scheduler.py` | Split counts, L2 head counts, semaphore, block-to-batch map |

## Pseudocode

Simplified from the pipeline ring:

```python
class Producer:
    def put(self, count, data):
        index = count % stages
        phase = (count // stages) & 1
        pipeline.producer_acquire_w_index_phase(index, phase)
        copy_async(data, buffers[index])
        pipeline.producer_commit_w_index(index)

class Consumer:
    def get(self, count):
        index = count % stages
        phase = (count // stages) & 1
        pipeline.consumer_wait_w_index_phase(index, phase)
        data = read(buffers[index])
        pipeline.consumer_release_w_index(index)
        return data
```

Simplified from the scheduler interface:

```python
class Scheduler:
    def initial_work_tile_info(self) -> WorkTileInfo: ...
    def get_current_work(self) -> WorkTileInfo: ...
    def prefetch_next_work(self) -> None: ...      # dynamic: claim ahead
    def advance_to_next_work(self) -> WorkTileInfo: ...
    def producer_tail(self) -> None: ...            # drain at the end

# The kernel:
work = scheduler.initial_work_tile_info()
while work.is_valid:
    scheduler.prefetch_next_work()
    m_block, head, batch, split = decode(work.tile_idx, work.split_idx)
    kernel_body(m_block, head, batch, split)
    work = scheduler.advance_to_next_work()
scheduler.producer_tail()
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `use_clc_scheduler` | `FwdConfig` | Uses the hardware CLC scheduler. |
| `is_static_persistent` | `FwdConfig` | Static persistent loop instead of dynamic. |
| `num_splits` | public API, config | Split-KV count; drives the per-batch split metadata. |
| `spt` | `BwdConfig` | Tiles per CTA in the backward scheduler. |
| `cluster_size` | `BwdConfig` | Cluster width the scheduler assumes. |
| `seqused_q`, `seqused_k`, `cu_seqlens` | public API | Inputs to the varlen decoder and prepare kernel. |
| `scheduler_metadata` | public API | Lets a caller reuse metadata and skip the prepare kernel; requires the default config. |

## How it connects

- **From §02**: the forward's scheduler warp consumes `WorkTileInfo` and its load/MMA/softmax warps synchronize through the pipelines in `pipeline.py`.
- **From §03**: the backward has its own pipelines (S/P/dP, dS, dKV, dP, dQ, LSE, dPsum) and its own LPT scheduler.
- **From §04**: `BlockInfo` is what makes tile costs uneven, and `SeqlenInfoQK` is what the varlen decoder is built from.
- **From §01**: the interface decides whether to run the prepare kernel or reuse caller-provided metadata.

## Not confirmed

- The exact LPT cost model was read but not measured against a real problem.
- The CLC path needs hardware support; this reading did not run it.
- The `SchedulerMetadataTensorsTorch` field names are paraphrased here; the source is the reference.
