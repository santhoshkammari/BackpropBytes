# 04. Softmax, masks and block bounds

> Scope: `flash_attn/cute/softmax.py`, `flash_attn/cute/mask.py`, `flash_attn/cute/seqlen_info.py`, `flash_attn/cute/block_info.py`. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    S["Score tile S (TMEM or registers)"] --> SM["Softmax.update_row_max"]
    SM --> RT{"rescale_threshold > 0 and the drop is small?"}
    RT -- yes --> KEEP["keep the old row max, scale = 1.0"]
    RT -- no --> RESC["row max grows, scale = exp2((old - new) * scale_log2)"]
    KEEP --> P["P = exp2(S * scale_log2 - row_max * scale_log2)"]
    RESC --> P
    P --> SUM["row_sum = row_sum * scale + sum(P)"]
    P --> OUT["P converted to input dtype, stored for the PV MMA"]
    M["AttentionMask.apply_mask"] --> S
    B["BlockInfo"] --> M
    Q["SeqlenInfoQK"] --> M
    Q --> B
```

The softmax is the algebra; the mask is which entries it is allowed to see; `SeqlenInfoQK` and `BlockInfo` decide which blocks of the grid contain any work at all.

## What this part does

- **Softmax.** Given a score tile and a running `(row_max, row_sum)`, compute the new maximum, the rescale factor for the already-accumulated output, the exponentiated probabilities, and the new row sum. Everything is in log2 units: `scale_log2 = softmax_scale * log2(e)`, so the exponential is `exp2`.
- **Mask.** Apply causal, local-window, sequence-length and user `mask_mod` bounds to a score tile, in the fastest available form for the architecture.
- **SeqlenInfo.** Turn a batch index into Q and K offsets and lengths for padded or varlen layouts, and map blocks to rows.
- **BlockInfo.** Given a Q block, which KV blocks can it see; given a KV block, which Q blocks can see it (the backward direction).

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_attn/cute/softmax.py` | 823 | `Softmax`, `SoftmaxSm100`, learnable sink, `score_mod` plumbing |
| `flash_attn/cute/mask.py` | 944 | `AttentionMask`, R2P bitmask helpers, SM100 scalar/vector mask paths |
| `flash_attn/cute/seqlen_info.py` | 330 | `SeqlenInfo`, `SeqlenInfoQK`, `SeqlenInfoQKNewK` |
| `flash_attn/cute/block_info.py` | 184 | `BlockInfo` and its block-range methods |

## How it works, step by step

### 1. The online softmax in log2 space

`Softmax.online_softmax` is the generic version. It reshapes the accumulator to an `(M, N)` view, then loops over rows:

```text
row_max_cur = fmax_reduce(acc_S_row, init = row_max[r])
row_max_cur = warp_reduction_max(row_max_cur, threads_in_group = 4)
row_max_prev, row_max[r] = row_max[r], row_max_cur
row_max_cur = 0 if row_max_cur == -inf            # keep exp2 finite
exp_row   = exp2(acc_S_row * scale_log2 - row_max_cur * scale_log2)
row_scale = exp2((row_max_prev - row_max_cur) * scale_log2)
row_sum   = fadd_reduce(exp_row, init = row_sum * row_scale)
store exp_row back into acc_S
```

Two details matter. The reduction is a two-step tree: a per-thread max over the row fragment, then a warp reduction across `threads_in_group = 4` threads. And `row_max` is replaced by 0 when it is `-inf`, so the first block (where every entry can be masked) does not produce `exp2(-inf - -inf)`.

`finalize` divides by the row sum and produces LSE. `rescale_O` multiplies the accumulated output by the row scale.

### 2. The SM100 variant and the rescale threshold

`SoftmaxSm100` is the same math tuned for TMEM and for one row per warp. Its extra fields are:

| Field | Meaning |
|---|---|
| `rescale_threshold` | If the max drop `(row_max_old - row_max_new) * scale_log2` is at least `-threshold`, keep the old maximum and set `acc_scale = 1.0`. The output is not rescaled. |
| `max_offset` | FP8 exponent offset: `2**max_offset` is the weight of an empty row. |
| `row_sum_unquantized` | Optional second sum that tracks the unquantized value when P is quantized. |

`update_row_max_from_local` is where the threshold lives:

```text
acc_scale_ = (row_max_old - row_max_safe) * scale_log2
acc_scale  = exp2(acc_scale_)
if rescale_threshold > 0 and acc_scale_ >= -rescale_threshold:
    row_max_new = row_max_old
    acc_scale   = 1.0
```

The trade is explicit: a slightly stale maximum gives a slightly larger exponent argument, which is safe in FP32 range, and it saves the whole correction pass over the O accumulator. `correction_rescale` in the forward is what would otherwise run.

`update_row_max_precomputed` is the SM103 path: the TMEM load instruction `tcgen05.ld.red` returns the row maximum as a side result, so the software `fmax` tree is skipped. The forward uses this only when there is no `mask_mod`.

### 3. Applying exp2 and converting

The SM100 helpers split the work:

- `scale_subtract_rowmax` computes `S * scale_log2 - row_max * scale_log2`.
- `apply_exp2_convert` applies `exp2` and converts to the operand dtype in one pass.
- `scale_apply_exp2_convert` fuses all three.
- `update_row_sum_quantized_streaming` accumulates the row sum as the values are streamed, so the sum does not need a second pass over the tile.

`floor_if_packed` handles the packed-FP32 pair arithmetic the correction warps use.

### 4. score_mod and learnable sinks

`call_score_mod` and `call_score_mod_bwd` call a user function on the score tile before the mask, with `(score, batch_idx, head_idx, ...)` and any auxiliary tensors. `apply_score_mod_inner` and `apply_score_mod_bwd_inner` are the vectorized wrappers.

The learnable sink is a per-head logit with no value vector. `apply_learnable_sink` folds it into the statistics:

```text
sink_log2 = sink_val * log2(e)            # the sink is not scaled by softmax_scale
if sink_log2 > row_max_log2:
    correction = exp2(row_max_log2 - sink_log2)
    row_sum = row_sum * correction + empty_row_sum
    row_max_log2 = sink_log2
elif sink_log2 != -inf:
    row_sum += exp2(sink_log2 - row_max_log2 + max_offset)
```

So a finite sink gives a zero output and `LSE = sink` when every key is masked. Under pack GQA, `load_learnable_sink` reads the sink for `packed_row % qhead_per_kvhead`, and padded query heads get `-inf`.

### 5. Masking: bounds first, elementwise second

`AttentionMask` is a frozen dataclass with the tile sizes, the `SeqlenInfoQK`, the window sides, the GQA pack factor and a `swap_AB` flag. `apply_mask` asserts that causal and local are not both set, builds an identity tensor in the tile's coordinate space, and partitions it through the MMA to learn each thread's coordinates. Then it takes one of several paths:

- **`apply_mask_sm100`**: the main SM100 path. Causal and window bounds become per-chunk thresholds.
- **`apply_mask_sm100_transposed`**: the same for the transposed layout used by the backward's S = K Qᵀ.
- **`apply_mask_mod_sm100_scalar`** and **`apply_mask_mod_sm100_vector`**: the general `mask_mod` path, scalar or vectorized.
- **`call_mask_mod`**: the plain per-element fallback.

### 6. R2P: masking 32 columns at a time

The fast path does not test each element. It builds a 32-bit keep mask for each 32-column chunk and applies it with the R2P (register-to-PTX predicate) instruction:

```text
r2p_bitmask_below(limit, s) = 0xFFFFFFFF >> max((s+1)*32 - limit, 0)   # keep columns < limit
r2p_bitmask_above(limit, s) = 0xFFFFFFFF << max(limit - s*32, 0)       # keep columns >= limit
```

`mask_r2p_lambda(X, mask_gen_fn)` takes a function `chunk_idx -> Uint32` and applies each mask to its chunk; `apply_packed_mask_chunk` applies one mask to one chunk. The shifts are unsigned 32-bit shifts through inline PTX (`shr_u32`, `shl_u32`), because a C shift by the type width is undefined behavior.

Two coordinate conversions sit in front of this:

- `sm90_col_to_r2p_idx(col_limit)`: SM90 MMA accumulator columns are not contiguous (`0, 1, 8, 9, 16, 17, ...`), so a column threshold is converted to an element threshold with `col // 8 * 2 + min(col % 8, 2)`.
- `row_to_r2p_idx(x, num_rep, num_wg)`: on the SM100 backward, two warp groups share TMEM and the TMEM load interleaves their rows. A row threshold is converted to an element index; rows in the gap between warp groups clamp to the boundary, which is safe because the thresholds are monotonic.

### 7. SeqlenInfo: offsets and lengths

`SeqlenInfoQK.create` reads either `cu_seqlens` (varlen) or a batch stride plus `seqused` (padded), and returns a frozen dataclass with:

- `offset_q`, `offset_k`: where this batch starts.
- `seqlen_q`, `seqlen_k`: how many tokens.
- `m_block_offset`, `n_block_offset`: which tile index this batch starts at, for the global block grid.
- `num_n_blocks`: how many KV blocks this batch has.

`offset_batch_Q` and `offset_batch_K` rebase a tensor for one batch. `SeqlenInfoQKNewK` is the decode variant where the new keys and the cached keys have different lengths (paged KV).

### 8. BlockInfo: which blocks exist

`BlockInfo.get_n_block_min_max(seqlen_info, m_block)` computes the KV block range for one Q block from the causal and local windows. The helpers carve it finer:

| Method | Purpose |
|---|---|
| `get_n_block_min_causal_local_mask` | The first block where the causal bound is inside the tile. |
| `get_n_block_min_before_local_mask` | The first block the left window allows. |
| `get_n_block_max_for_m_block` | The upper bound for one Q block. |
| `has_kv_work(n_min, n_max)` | True if the range is non-empty. |
| `get_m_block_min_max(seqlen_info, n_block)` | The backward direction: which Q blocks can see this KV block. |
| `get_n_block_k_new_min_max` | The decode split between cached and new KV blocks. |

The forward walks `reversed(range(n_min, n_max))`. The backward walks the Q range for a fixed KV block. Causal attention is why these ranges are triangles and not rectangles.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `Softmax` | `softmax.py` | `scale_log2`, `num_rows`, `row_max`, `row_sum`, `arch`, `softmax_scale` |
| `SoftmaxSm100` | `softmax.py` | The above plus `rescale_threshold`, `max_offset`, `row_sum_unquantized` |
| `AttentionMask` | `mask.py` | `tile_m`, `tile_n`, `seqlen_info`, `window_size_left/right`, `qhead_per_kvhead_packgqa`, `swap_AB` |
| `SeqlenInfoQK` | `seqlen_info.py` | Q/K offsets, lengths, block offsets, block counts |
| `SeqlenInfoQKNewK` | `seqlen_info.py` | The decode variant with separate new-key lengths |
| `BlockInfo` | `block_info.py` | `tile_m`, `tile_n`, causal/local flags, window sides, split count, pack GQA factor |

## Pseudocode

Simplified from `SoftmaxSm100.update_row_max`, `apply_exp2_convert` and the R2P mask path:

```python
def softmax_step(S_row, is_first):
    if is_first:
        row_max_new = fmax(S_row)
        scale = 0.0                       # first block zero-initializes O
    else:
        row_max_new = fmax(S_row, init=row_max)
        drop = (row_max - row_max_new) * scale_log2
        scale = exp2(drop)
        if rescale_threshold > 0 and drop >= -rescale_threshold:
            row_max_new, scale = row_max, 1.0
    row_max = row_max_new
    P = exp2(S_row * scale_log2 - row_max * scale_log2)
    row_sum = row_sum * scale + sum(P)
    return P, scale

def mask_tile(S, m_block, n_block, causal, window, mask_mod):
    for chunk in range(ceil(tile_n / 32)):
        if mask_mod is not None:
            bits = mask_gen(mask_mod, chunk, coords)
        else:
            bits = 0xFFFFFFFF
            if causal:  bits &= r2p_bitmask_below(causal_limit(chunk), chunk)
            if window:  bits &= r2p_bitmask_above(window_limit(chunk), chunk)
        apply_packed_mask_chunk(S, chunk, bits)   # out-of-bound -> -inf
```

Simplified block ranges:

```python
def kv_blocks_for_q_block(m_block, seqlen, causal, window):
    n_min = 0
    n_max = seqlen.num_n_blocks
    if causal or window.left >= 0:
        n_min = max(0, (m_block * tile_m + seqlen_q_offset - window_left) // tile_n)
    if causal or window.right >= 0:
        n_max = min(n_max, ceil((m_block * tile_m + tile_m + seqlen_q_offset + window_right) / tile_n))
    return n_min, n_max

def q_blocks_for_kv_block(n_block, seqlen, causal, window):
    # the same triangle, walked the other way; used by the backward
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `rescale_threshold` | `SoftmaxSm100`, from the forward config | Skip the O rescale when the max barely moves. |
| `max_offset` | `SoftmaxSm100` | FP8 empty-row weight `2**max_offset`. |
| `causal`, `window_size_left/right` | public API → `AttentionMask`, `BlockInfo` | Which entries survive and which blocks are visited. |
| `mask_mod` | public API | A Python function replaces causal and window entirely. |
| `score_mod` | public API | A Python function runs before masking. |
| `learnable_sink` | public API | Per-head sink logit in the denominator. |
| `pack_gqa`, `qhead_per_kvhead` | `AttentionMask`, `load_learnable_sink` | Changes row-to-head mapping. |
| `swap_AB` | `AttentionMask` | Transposed mask layout for the backward. |
| `ex2_emu_freq`, `ex2_emu_start_frg` | `FwdConfig` | Replaces some `exp2` with an emulation sequence. |

## How it connects

- **From §02**: the forward softmax warps call `SoftmaxSm100` and `AttentionMask`; the correction warps consume the `row_scale` it produces.
- **From §03**: the backward uses the same mask class with `swap_AB=True` and the log2 LSE.
- **From §05**: `BlockInfo` feeds the tile scheduler's work estimate and the kernel's block loop.
- **From §07**: `SeqlenInfoQKNewK` is the paged decode variant; `row_to_r2p_idx` exists because two warp groups share TMEM.

## Not confirmed

- The exact SM103 hardware reduction path depends on the target architecture; it is guarded by an architecture check that this reading did not execute.
- The relative cost of the threshold shortcut was not measured.
- The R2P instruction is emitted only when the chunk loop is `range_constexpr`; the source says so, but we did not inspect the generated PTX.
