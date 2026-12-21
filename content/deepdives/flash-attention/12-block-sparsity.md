# 12. Block sparsity: turning a mask function into block lists

> Scope: `flash_attn/cute/block_sparsity.py`, `flash_attn/cute/block_sparse_utils.py`, `flash_attn/cute/compute_block_sparsity.py`, `flash_attn/cute/cu_blocks_kernel.py`, plus the block-sparse paths of `flash_fwd_sm100.py`, `flash_bwd_sm100.py` and `interface.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    MM["user mask_mod(a, b, batch, head)"] --> CB["compute_block_sparsity"]
    CB --> BK["BlockSparsityKernel on the GPU<br/>sample each block: full, partial or empty"]
    BK --> T["BlockSparseTensorsTorch<br/>mask_block_cnt/idx, full_block_cnt/idx"]
    T --> N["normalize_block_sparse_tensors<br/>shape checks, broadcast, subtile factors"]
    N --> NC["NormalizedBlockSparseConfig"]
    NC --> C["to_cute_block_sparse_tensors"]
    C --> CT["BlockSparseTensors (CuTe tensors)"]
    CT --> P["producer warp: load only listed KV blocks"]
    CT --> S["softmax warp: consume the list in reverse, mask partial blocks"]
    CT --> B["backward: Q block lists, dq_write_order"]
```

A block-sparse kernel does the same attention, but it never looks at a KV block that the mask would have wiped out, and it treats a fully inside block as unmasked.

## What this part does

Block sparsity is the FlexAttention-style feature: the caller supplies a `mask_mod`, a Python function of query index, key index, batch and head. Instead of evaluating it for every element, the system evaluates it per block:

- A block entirely inside the mask is **full**: no elementwise masking is needed.
- A block partly inside is **partial**: it is kept and masked elementwise.
- A block entirely outside is **dropped**: it is never loaded.

The result is two sorted lists per (head, m_block): a list of partial block indices with a count, and a list of full block indices with a count. The kernel walks those lists instead of the dense range.

What goes in: Q, K, V, the block-sparse metadata (or a `mask_mod` from which it is built), `cu_seqlens` for varlen, and the usual config.

What comes out: the same O and LSE as dense attention, but only the listed blocks were ever loaded.

## File map

| Path | Lines | What it does |
|---|---|---|
| `block_sparsity.py` | 703 | Data structures, normalization, shape inference, dq write order, `fast_sampling` |
| `block_sparse_utils.py` | 1,950 | Runtime producer and consumer for the block lists, forward and backward, SM90 and SM100 |
| `compute_block_sparsity.py` | 553 | `BlockSparsityKernel` and the host function `compute_block_sparsity` |
| `cu_blocks_kernel.py` | 182 | `CuSeqlensToBlocksKernel`, `CuBlocksToBatchKernel` |

## How it works, step by step

### 1. The metadata structures

`BlockSparseTensorsTorch` is what a caller passes in or what the compute kernel returns:

| Field | Meaning |
|---|---|
| `mask_block_cnt` | Number of partial blocks per (head, m_block). |
| `mask_block_idx` | The partial block indices, packed. |
| `full_block_cnt` | Number of full blocks per (head, m_block). |
| `full_block_idx` | The full block indices, packed. |
| `cu_total_m_blocks` | Cumulative M blocks per batch, for varlen. |
| `cu_block_idx_offsets` | Offsets into the packed index arrays per batch. |
| `block_size` | `(tile_m, tile_n)` the lists were built for. |
| `dq_write_order`, `dq_write_order_full` | The order in which the backward writes dQ. |
| `spt` | Whether the tile scheduler uses split-per-tile metadata. |

`BlockSparseTensors` is the same fields as CuTe tensors, and it implements `__new_from_mlir_values__` so it can cross the Python/MLIR boundary like `WorkTileInfo` (§05).

### 2. Building the lists on the GPU

`compute_block_sparsity(...)` is the host entry, and `BlockSparsityKernel` is the kernel. For every (batch, head, m_block, n_block) it decides full, partial or empty by evaluating the mask. Two modes:

- **Exact**: check every element of the block, which is correct for any mask.
- **Fast sampling**: check five points (four corners plus the center). `use_fast_sampling` is turned on when the caller asks for it or when the `mask_mod` advertises it through a `use_fast_sampling` attribute; `fast_sampling(mask_mod)` in `block_sparsity.py` is the helper that reads it. The docstring is honest that this is much faster but only suitable for masks where the five-point check is sufficient.

For varlen, `cu_seqlens_q` and `cu_seqlens_k` (or `seqused_*`) define the per-batch ranges, and `cu_block_idx_offsets` is derived from the per-batch K lengths if the caller did not supply it.

### 3. Normalizing

`normalize_block_sparse_tensors` and `normalize_block_sparse_config` check shapes, expand broadcast dimensions, and infer the expected shapes when they are not given (`infer_block_sparse_expected_shapes`, `get_block_sparse_expected_shapes`, `get_block_sparse_expected_shapes_bwd`). The result is a `NormalizedBlockSparseConfig` with:

- The normalized tensors.
- A broadcast pattern (`get_block_sparse_broadcast_pattern`).
- `q_subtile_factor` and `kv_subtile_factor`: how many kernel tiles one sparse block covers, from `get_sparse_q_block_size`.

The subtile factors matter: the caller's block size need not equal the kernel's tile size, so one sparse block index may map to several physical KV blocks. `sparse_physical_n_block_forward` does that mapping in the kernel.

`is_block_sparsity_enabled(tensors)` is the quick check, and `to_cute_block_sparse_tensors` does the final conversion.

### 4. Producing the loads

On the producer side, `produce_block_sparse_loads` (SM90) and `produce_block_sparse_loads_sm100` walk the lists for this (head, m_block, split) and issue TMA loads for each listed block.

The SM100 version's docstring records a hardware constraint: SM100 uses `PipelineTmaUmma`, which does not support `extra_tx_count`, so the loads use simplified block processing that calls `producer_acquire` without extras.

Two details from the code:

- `split_block_range(block_count, split_idx, num_splits)` divides a list among split-KV CTAs. Both the partial and the full lists are split.
- Q is loaded with the first block of whichever list comes first. The code tracks `q_phase_flipped` so the Q pipeline phase stays correct when the partial list is empty, or when the full list follows the partial one.

`_get_curr_blocksparse_tensors` looks up this row's counts and indices. The varlen variant uses 2-D `[nheads, total_m_blocks]` tensors and computes the per-batch offset from `cu_block_idx_offsets` when it exists, or from `m_block_offset * sparse_num_n_blocks` otherwise.

### 5. Consuming the list

`softmax_block_sparse_sm100` is the softmax side. It walks the list in reverse (the same reverse order as the dense loop), and for each block calls `softmax_step` with a mask function. `softmax_block_sparse_sm100_list` shows the policy:

- The first KV fragment of the list gets the full sequence-length mask.
- The remaining fragments of the same coarse block can skip masking if `allow_unmasked_inner_blocks` is set and the M boundary does not need a check.
- Blocks that came from the full list get no mask at all.

So "full" means the elementwise mask is skipped, not that the block is treated differently by the MMA.

### 6. The empty-tile contract

A tile can have zero active KV blocks. The kernel still has to keep every warp in step, and `handle_block_sparse_empty_tile_correction_sm100` does it. Its docstring, and the `NOTE [SM100 block-sparse empty tiles: mbarrier contract]` it references, describe the protocol:

- The softmax warp group still arrives on `mbar_softmax_corr_full` as a synthetic "no work" signal.
- The correction warp group seeds the stats for fully masked rows: `row_sum = 1`, `row_max_log2 = -inf` (or the sink value).
- It runs `correction_epilogue` with `scale = 0` and `zero_fill=True`, so the output tile is written as zeros regardless of what was in TMEM before.
- It waits on `mbar_softmax_corr_full` and arrives on `mbar_softmax_corr_empty` (and the epilogue barriers), so the phases stay aligned across tiles.
- It does not touch `mbar_P_full_*`, because no P is produced.

This is the kind of detail that separates a working sparse kernel from one that hangs on the first empty tile.

### 7. The backward

The backward consumes Q block lists instead of KV block lists, because it fixes a KV block and walks Q blocks (§03):

- `produce_block_sparse_q_loads_bwd_sm100_default` and `produce_block_sparse_q_loads_bwd_sm100_2cta_hdim192` for SM100, `_sm90` for SM90.
- `get_block_sparse_iteration_info_bwd` and `get_m_block_from_iter_bwd` map an iteration to an m_block.
- `get_total_q_block_count_bwd` counts the work.
- `dQaccum_store_block_sparse_bwd_sm90` and `_store_one_dQaccum_sm90` write the dQ accumulation.

dQ is accumulated in whatever order the sparse list gives, so a deterministic result needs a fixed write order. That is what `compute_dq_write_order` and `compute_dq_write_order_from_block_mask` produce, and the interface asserts that a deterministic block-sparse backward has `dq_write_order` (and `dq_write_order_full` when there are full blocks).

The interface is strict about the direction metadata. Its docstring says that in training, supplying only one direction's block lists without a `mask_mod` raises `ValueError`: the backward needs its own lists or a mask that describes the complete sparse attention mask, and equivalence between the lists and the mask is the caller's responsibility.

### 8. Block-sparse limits

From the interface:

- SM120 does not support block-sparse backward, and also not `mask_mod` backward.
- Block sparsity and Qv (MLA) cannot be combined.
- Varlen block sparsity requires `cu_total_m_blocks`.
- Block sparsity contributes its block size to the config selection.

### 9. cu_blocks_kernel

`CuSeqlensToBlocksKernel` converts `cu_seqlens` into per-batch block counts and their cumulative totals. `CuBlocksToBatchKernel` maps a global block index back to its batch. They are the varlen index machinery the block-sparse metadata needs, kept as small standalone kernels.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `BlockSparseTensorsTorch` | `block_sparsity.py` | Counts, indices, offsets, block size, dq write orders, spt |
| `BlockSparseTensors` | `block_sparsity.py` | The CuTe-tensor form |
| `NormalizedBlockSparseConfig` | `block_sparsity.py` | Tensors, broadcast pattern, subtile factors |
| `BlockSparsityKernel` | `compute_block_sparsity.py` | Tile sizes, mask function, aux tensors, sampling mode |
| `CuSeqlensToBlocksKernel`, `CuBlocksToBatchKernel` | `cu_blocks_kernel.py` | Varlen block indexing |

## Pseudocode

Simplified from the producer and the softmax consumer:

```python
def produce_blocks_sparse(tensors, head, m_block, split_idx, num_splits):
    mask_cnt, mask_idx, full_cnt, full_idx = tensors_for(head, m_block)
    mask_begin, mask_end = split_range(mask_cnt * kv_subtile, split_idx, num_splits)
    full_begin, full_end = split_range(full_cnt * kv_subtile, split_idx, num_splits)
    first = True
    for list_idx, begin, end in ((mask_idx, mask_begin, mask_end), (full_idx, full_begin, full_end)):
        for i in range(begin, end):
            n_block = physical_n_block(list_idx, i)
            kv_producer_acquire()
            load_KV(n_block, load_Q=first)
            kv_producer_commit()
            first = False

def softmax_blocks_sparse(tensors, head, m_block, softmax_step):
    total = total_block_count(tensors, head, m_block)
    if total == 0:
        signal_no_work()             # the empty-tile mbarrier contract
        return
    for i in reversed(range(total)):
        n_block = physical_n_block(i)
        is_partial = i < partial_count
        softmax_step(n_block, mask_fn=seqlen_mask if is_partial else None)
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `block_size` | `BlockSparseTensorsTorch` | The granularity of the lists; converted to subtile factors. |
| `compute_full_blocks` | `compute_block_sparsity` | Whether to compute the full list or only partial blocks. |
| `use_fast_sampling` | `compute_block_sparsity` | Five-point sampling instead of exact. |
| `mask_mod` | public API | Supplies the mask; also the fallback when only one direction's lists are given. |
| `block_sparse_tensors`, `block_sparse_tensors_bwd` | public API | Explicit lists per direction. |
| `deterministic` | public API | Requires `dq_write_order` in block-sparse backward. |
| `kv_subtile_factor`, `q_subtile_factor` | `NormalizedBlockSparseConfig` | Sparse block to kernel tile ratio. |

## How it connects

- **From §01**: the interface normalizes the metadata, picks tile sizes that divide the sparse block size, and asserts the direction rules.
- **From §02 and §03**: the forward and backward kernels have block-sparse branches in their load, softmax and correction warps.
- **From §04**: the elementwise `mask_mod` path is the fallback; block sparsity is the precomputed version of the same idea.
- **From §05**: the scheduler sees the block counts through the metadata and the `spt` flag.
- **From §08**: sparse MLA uses top-k indices rather than block masks, a different mechanism for a different problem.

## Not confirmed

- The exact sampling rule of the compute kernel is read from the source, but we did not check it against a reference mask on real tensors.
- The empty-tile mbarrier contract is described from the docstrings and the code; no runtime hang test was possible here.
- Which masks are "suitable" for five-point sampling is the caller's judgment; the code only reads the flag.

