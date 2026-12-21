# 07. Paged KV, decode and pack GQA

> Scope: `flash_attn/cute/paged_kv.py`, `flash_attn/cute/pack_gqa.py`, `flash_attn/cute/flash_fwd_decode_sm100.py`, `flash_attn/cute/flash_fwd_hd512_sm100.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    subgraph PG["Pack GQA"]
        Q1["Q: (seqlen, headdim, nheads, batch)"] --> PL["pack_gqa_layout"]
        PL --> Q2["Q: ((qhead_per_kvhead, seqlen), headdim, nheads_kv, batch)"]
        Q2 --> TMA["TMA view: qheads_first_tma_view"]
        TMA --> K1["one tile per KV head, M covers all its Q heads"]
    end
    subgraph PK["Paged KV"]
        T["logical token index"] --> D["divmod by page_size"]
        D --> O["in-page offset"]
        D --> P["page index"]
        PT["page table row"] --> PH["physical page"]
        P --> PH
        PH --> PTR["64-bit pointer into the K/V pool"]
        O --> PTR
        PTR --> CP["cp.async or TMA into SMEM"]
    end
    subgraph DC["Decode"]
        QD["few query rows, long KV"] --> SA["SwapAB: KV becomes the M axis"]
        SA --> RING["KV ring, one stage below the deepest that fits"]
        RING --> SPL["split stats: publish 1/L per split"]
        SPL --> COMB["combine partials with LSE"]
    end
```

Three features that share one theme: the data layout is not the natural one, so the kernel reshapes it before the MMA.

## What this part does

- **Paged KV.** The KV cache is a pool of fixed-size pages. A page table maps a logical token to a physical page and an offset inside it. The attention kernel must read K and V through that indirection without a separate gather kernel.
- **Decode.** Generation has one (or a few) query rows and a long KV cache. The useful MMA shape is the transpose of training attention, so the decode kernel swaps A and B.
- **Pack GQA.** Several query heads share one KV head. Instead of looping, the kernel folds those query heads into the M dimension of one tile.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_attn/cute/paged_kv.py` | 285 | `resolve_paged_token`, `PagedKVManager`: page-table load, pointer computation, `cp.async` KV copy |
| `flash_attn/cute/pack_gqa.py` | 371 | `pack_gqa_layout`, `unpack_gqa_layout`, TMA views, `PackGQA` with `load_Q`, `store_LSE`, `store_O` |
| `flash_attn/cute/flash_fwd_decode_sm100.py` | 1,790 | `_SwapABCore`, `FlashAttentionForwardSm100SwapAB`, paged decode helpers |
| `flash_attn/cute/flash_fwd_hd512_sm100.py` | 1,956 | `FlashAttentionForwardHd512Sm100`, head-dim-512 decode/MLA forward with a paged `cp.async` load path |

## How it works, step by step

### 1. Token to page to pointer

`resolve_paged_token(page_table_row, token_index, page_size, valid, leftpad)` is the whole indirection in six lines:

```text
logical_token = token_index + leftpad
page_idx, page_offset = divmod(logical_token, page_size)
page = page_table_row[page_idx] if valid else 0
return page, page_offset
```

When `page_size` is a `FastDivmodDivisorV2`, one instruction gives both quotient and remainder. Left padding is applied before the division, so a padded sequence keeps the same logical-to-physical mapping as an unpadded one. `valid` guards the page-table read only: an invalid token returns page zero but keeps its offset, matching the gather path. The docstring is explicit that no MMA geometry is implied.

### 2. PagedKVManager

`PagedKVManager.create` builds the copy plan for one `(batch, head)`:

- Views the page table as `mPageTable[bidb, None]` and K/V as `[None, None, bidh, None]`.
- Chooses a 128-bit `cp.async` copy atom and a thread/value layout over the head-dim rows.
- `page_entry_per_thread = ceil(n_block_size / num_threads)`: each thread owns that many KV rows of the block.
- Builds predicate tensors `tKpK` and `tVpV` for the head dimension.
- Notes the layout difference: on SM100 V is stored transposed in global memory as `(dv, page_size, num_pages)`; on SM80/SM90/SM120 V keeps K's `(page_size, dv, num_pages)` layout.

`load_page_table(n_block)` then reads, per thread, the page and offset of each row it owns. `compute_X_ptr` turns each `(page, offset)` pair into a 64-bit address of the K or V pool, honoring the transposed V layout. `load_KV(n_block, sX, "K" or "V")` issues the copies row by row, with `should_load` predicates for rows past `seqlen_k`, and `shuffle_sync` to broadcast the pointer to the threads that copy that row. On SM100 it flattens the shared-memory view and transposes V to `(d, page_size)`.

The TMA alternative is used where the page size matches the tile: the kernel patches the TMA descriptor per work tile (see §02) instead of copying with `cp.async`.

### 3. Pack GQA

`pack_gqa_layout(T, qhead_per_kvhead, nheads_kv, head_idx, seqlen_idx, kv_head_stride_factor)` rewrites a tensor's shape and strides so the query-head axis is folded into the sequence axis:

| Tensor | Before | After |
|---|---|---|
| Q / O | `(seqlen, headdim, nheads, batch)` | `((qhead_per_kvhead, seqlen), headdim, nheads_kv, batch)` |
| LSE | `(seqlen, nheads, batch)` | `((qhead_per_kvhead, seqlen), nheads_kv, batch)` |

No data moves: only shape and strides change. Row `r` of the packed sequence is query head `r % qh` at token `r // qh`.

The helpers handle the edges:

- `qheads_first_tma_view` gives TMA a view where the query heads are the outer mode.
- `regroup_padded_qheads` regroups when the head count is padded.
- `make_packgqa_tiled_tma_atom` builds the TMA atom for the packed layout.
- `unpack_gqa_layout` reverses the transform for stores.
- `PackGQA` is the runtime object: `compute_ptr`, `load_Q`, `store_LSE`, `store_O`.

A `NOTE [bwd pack_gqa]` comment in the file records that the SM100 backward packs the same way: one tile iterates over the packed rows per KV head, and dK/dV stay in TMEM across the group, so there is no FP32 dK/dV accumulation and no postprocess for them. The scratch buffers (LSE, dPsum, dQaccum, dQ semaphores) are allocated in packed row order.

The softmax side is aware of packing too: `load_learnable_sink` reads the sink for `packed_row % qhead_per_kvhead`, and padded heads get `-inf` (§04).

### 4. Decode: SwapAB

`_SwapABCore` in the decode file is built for the shape of generation: `tile_hq` query rows (1 to 32) against `tile_n` keys (128 to 256). The QK MMA with M = query rows would leave the tensor core mostly idle, so the operands are swapped: the KV axis becomes M, and the small query axis becomes N. That is the `SwapAB` name.

Details from the class:

- `tile_hq in (1, 2, 4, 8, 16, 32)`, `tile_n % 128 == 0 and tile_n <= 256`, head dims multiples of 16.
- `mask_mod` may declare `__vec_size__`, which must divide 32 or be a multiple of 32.
- Shared storage is one struct: mbarriers for Q, KV, S, P and O; a TMEM holding buffer; per-head running max; per-warp row sums for the split statistics; and `sP`, `sQ`, and one `sKV` ring that is also reused for O.
- `plan_kv_ring` sizes the KV stages: it starts from the deepest ring that fits shared memory and goes one stage below. The docstring gives the measured reason: the deepest ring was up to 4% slower for head_dim 64 MHA decode on B200 (13 vs 12 stages), and the heuristics were tuned at that depth.

The KV ring is fed by `kv_cache_block`, which computes the `(unit, page * heads + head)` coordinates of each 128-token MMA unit of a KV block. A unit is one 128-token subtile. If a page table is present, `page_size % unit_tokens == 0`, so a unit lies in one page, and a 256-token block can span two pages. Two edge rules from the docstring:

- A unit wholly past `seqlen_k` gets an out-of-range page so its TMA loads zero-fill while still crediting the transaction bytes. Reading an unowned page could return NaN.
- A unit that straddles `seqlen_k` loads whole page rows, so tokens past `seqlen_k` inside a used page must be finite. The tests encode this as the paged padding contract.

`store_split_stats` writes the per-split partial statistics so the combine kernel can merge them.

### 5. Head dimension 512

`FlashAttentionForwardHd512Sm100` subclasses `FlashAttentionMLAForward1CtaSm100`. It handles the DeepSeek-style MLA shape where the value path is 512 wide. It has its own `tmem_acc_layout`, `_hd512_blocks`, a TMA load and a paged `cp.async` load path, separate `mma_S` and `mma_PV`, and its own `softmax_loop`, `softmax_step` and `correction_loop`. The 512-wide head is why it is a separate class instead of a tile-size choice: the accumulator layout and the load path differ.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `PagedKVManager` | `paged_kv.py` | Page table, K/V pools, page-size divmod, sequence length, left pad, copy atoms, per-thread page and offset registers, predicates |
| `PackGQA` | `pack_gqa.py` | Packed pointers for Q, LSE and O plus the pack factor |
| `_SwapABCore` | `flash_fwd_decode_sm100.py` | `tile_hq`, `tile_n`, head dims, stages, shared storage, MMA tilers |
| `FlashAttentionForwardSm100SwapAB` | `flash_fwd_decode_sm100.py` | The decode kernel built on the core |
| `FlashAttentionForwardHd512Sm100` | `flash_fwd_hd512_sm100.py` | The 512-wide MLA forward |

## Pseudocode

Simplified from the paged KV path:

```python
def load_kv_block(n_block, sX, which):
    for i in range(rows_per_thread):
        row = thread_row(i)
        valid = row < n_block_size and n_block * n_block_size + row < seqlen_k
        page, offset = resolve_paged_token(page_table, n_block * n_block_size + row,
                                          page_size, valid, leftpad_k)
        ptr[i] = address_of(pool_X, page, offset)      # V transposed on SM100
    for m in range(rows_this_thread_copies):
        ptr_m = shuffle_sync(ptr[m // threads_per_row], m % threads_per_row)
        cp_async_128b(ptr_m, sX[m], pred=row_valid(m))
```

Simplified from pack GQA:

```python
def pack(Q, qh, nheads_kv):
    # shape only: ((qh, seqlen), headdim, nheads_kv, batch)
    return make_tensor(Q.iterator, layout(shape=((qh, Q.shape[0]), Q.shape[1], nheads_kv, Q.shape[3]),
                                         stride=((Q.stride[2], Q.stride[0]), Q.stride[1], Q.stride[2] * qh, Q.stride[3])))
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `pack_gqa` | public API, `FwdConfig` | `None` lets the heuristic decide; `True`/`False` forces packing. |
| `qhead_per_kvhead` | derived from head counts | The pack factor. |
| `page_table`, `page_size` | public API | Enables paged KV; page size comes from V's shape. |
| `leftpad_k` | public API | Shift applied before the page divmod. |
| `seqused_k` | public API | Length of the KV cache per batch. |
| `num_splits` | public API | Decode splits the KV axis and combines with LSE. |
| `tile_hq`, `tile_n` | decode config | Rows and keys per tile. |
| `varlen` with paged KV | public API | Both can be on at once; the interface checks the page-table range fits 32 bits. |

## How it connects

- **From §01**: the interface detects paged KV from the tensor ranks, chooses packing, and routes decode shapes to the SwapAB or hd512 classes.
- **From §02**: the forward's load warp calls the paged load path or patches the TMA descriptor.
- **From §03**: the backward packs GQA the same way and keeps dK/dV in TMEM across the group.
- **From §04**: `SeqlenInfoQKNewK` is the decode length split; sink loading is pack-aware.
- **From §06**: the decode kernel is built on TMEM, tcgen05 and TMA.
- **From §08**: hd512 is the MLA value path.

## Not confirmed

- The measured 4% ring-depth result is quoted from the source comment; we did not re-measure it.
- The exact TMA descriptor patching sequence for paged KV is spread across `flash_fwd_sm100.py` and `tensormap_utils.py`; this section describes its role, not every field.
- No decode kernel was run.
