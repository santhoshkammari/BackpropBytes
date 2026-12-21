# 09. The original CUDA kernel: FA2 on Ampere

> Scope: `csrc/flash_attn/src/`: `flash_fwd_kernel.h`, `flash_bwd_kernel.h`, `kernel_traits.h`, `softmax.h`, `mask.h`, `flash.h`, the launch templates, and the generated per-shape `.cu` files. Source: FlashAttention commit `0d03763`.

## In one picture

```mermaid
flowchart TD
    PY["Python: flash_attn_func"] --> EXT["flash_attn_2_cuda extension"]
    EXT --> H["flash.h: Flash_fwd_params / Flash_bwd_params"]
    H --> GEN["generated .cu: one per dtype, head dim, causal"]
    GEN --> LT["flash_fwd_launch_template.h"]
    GEN --> BT["flash_bwd_launch_template.h"]
    LT --> KT["Flash_fwd_kernel_traits"]
    BT --> KTB["Flash_bwd_kernel_traits"]
    KT --> FK["flash_fwd_kernel.h: compute_attn_1rowblock"]
    KTB --> BK["flash_bwd_kernel.h: compute_dq_dk_dv_1colblock"]
    FK --> SM["softmax.h: Softmax / scale_apply_exp2"]
    FK --> MK["mask.h: apply_mask_causal / local"]
    BK --> SM
    BK --> MK
    FK --> UT["utils.h, block_info.h, dropout.h, alibi.h, rotary.h"]
```

FA2 is C++ template code: one algorithm written once, compiled into dozens of kernels by the template parameters, and stitched together by generated one-line translation units.

## What this part does

This is the classic FlashAttention-2 implementation for Ampere (SM80), and it still builds for parts of SM90. It provides the forward and backward attention kernels behind the FA2 Python API (`flash_attn/flash_attn_interface.py`, §01). It is the reference these guides' other kernels are read against: the same online softmax, the same triangle, the same LSE.

What goes in: Q, K, V (packed or separate), `cu_seqlens`, dropout bits, ALiBi slopes, softcap, window bounds, and the `Flash_fwd_params` / `Flash_bwd_params` structs.

What comes out: O and LSE; for the backward, dQ, dK, dV.

## File map

| Path | Lines | What it does |
|---|---|---|
| `flash_fwd_kernel.h` | 1,306 | `compute_attn_1rowblock`, `compute_attn_1rowblock_splitkv`, `combine_attn_seqk_parallel`, `get_lse_tile` |
| `flash_bwd_kernel.h` | 841 | `compute_dq_dk_dv_1colblock`, `compute_dq_dk_dv`, `compute_dq_dk_dv_seqk_parallel` |
| `flash_fwd_launch_template.h` | 328 | Grid, shared memory, tile choice per head dim, kernel launch |
| `flash_bwd_launch_template.h` | 308 | The backward launch, plus the dot/dO/O, clear dKV, convert dQ and convert dKV kernels |
| `flash_bwd_preprocess_kernel.h` | 383 | The backward preprocess |
| `kernel_traits.h` | 344 | `Flash_kernel_traits`, `Flash_fwd_kernel_traits`, `Flash_bwd_kernel_traits` |
| `softmax.h` | 189 | `scale_apply_exp2`, `max_scale_exp2_sum`, `reduce_max`, `reduce_sum`, `Softmax<kNRows>` |
| `mask.h` | 214 | `apply_mask`, `apply_mask_local`, `apply_mask_causal`, `apply_mask_causal_w_idx`, `Mask<...>` |
| `flash.h` | 198 | `Qkv_params`, `Flash_fwd_params`, `Flash_bwd_params`, and the `run_mha_*` declarations |
| `utils.h` | 413 | CUTE helpers: layout conversion, tile copies, predicates |
| `block_info.h` | 49 | Which KV blocks a Q block visits |
| `dropout.h`, `alibi.h`, `rotary.h`, `philox.cuh` | 95, 75, 153, — | Dropout, ALiBi, rotary, RNG |
| `static_switch.h` | 111 | `BOOL_SWITCH`, `EVENMN_SWITCH`, the macros that expand template dispatches |
| `generate_kernels.py` | — | Writes the per-shape `.cu` files |
| `flash_{fwd,bwd}_hdim*_{fp16,bf16}[_causal]_sm80.cu` | ~1 line each | Explicit instantiations, one per shape |

## How it works, step by step

### 1. The template explosion

`generate_kernels.py` holds the lists: `SM = [80]`, `HEAD_DIMENSIONS = [32, 64, 96, 128, 192, 256]`, `DTYPE_MAP = {fp16, bf16}`, `IS_CAUSAL = [false, true]`. For each combination it writes a `.cu` file whose whole body is one explicit instantiation:

```cpp
template<>
void run_mha_fwd_<cutlass::half_t, 128, true>(Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_hdim128<cutlass::half_t, true>(params, stream);
}
```

Three forward families are generated: plain, split-KV, and split-KV aligned. The split-align tree is put in its own translation unit so the compiler can build them in parallel, and the dispatcher refers to it with an `extern template` declaration instead of re-instantiating it.

So a head dim of 128 with fp16 and causal masking is a different compiled kernel from the same head dim with bf16 and no masking. The templates let one source produce all of them.

### 2. Kernel traits

`Flash_kernel_traits<kHeadDim, kBlockM, kBlockN, kNWarps, elem_type>` is the compile-time configuration. It defines:

- The shared-memory layouts for Q, K, V and O.
- The MMA tile shape `TileShape_MNK` and the `TiledMma`.
- The `TiledCopy` atoms for global-to-shared and shared-to-register copies.
- The thread count (`kNThreads = kNWarps * 32`).

`Flash_fwd_kernel_traits` adds `Is_Q_in_regs` and `Share_Q_K_smem`: whether Q stays in registers, and whether Q and K share the shared-memory buffer. Both are Ampere-specific memory-budget choices. `Flash_bwd_kernel_traits` configures the backward's additional operands (dO, dS, dP).

### 3. Forward: one row block

`compute_attn_1rowblock<Kernel_traits, ...>(params, bidb, bidh, m_block)` is the main forward. It is the FA2 algorithm:

1. Load the Q tile for this `(batch, head, m_block)`.
2. Compute the KV block range from `block_info.h` (causal and local bounds).
3. Walk the KV blocks. For each: load K and V, run the QK MMA, apply the mask, update `(row_max, row_sum)`, rescale O, run the PV MMA.
4. Normalize by the row sum and write O and LSE.

`compute_attn_1rowblock_splitkv` is the same with the KV axis split across CTAs. Each CTA writes a partial O and a partial LSE, and `combine_attn_seqk_parallel` merges them:

```text
m = max(lse_i)
O = sum(exp(lse_i - m) * O_i) / sum(exp(lse_i - m))
lse = m + log(sum(exp(lse_i - m)))
```

`get_lse_tile` computes the address of a batch/head/m_block LSE tile, with the offsets for varlen.

The dispatch at the bottom of the file, `compute_attn` and `compute_attn_splitkv`, chooses between the two by a runtime flag.

### 4. Softmax

`softmax.h` is the shared math, written on CUTE tensors laid out as `(MMA=4, MMA_M, MMA_N)`:

- `reduce_max<zero_init>(scores, row_max)`: a max reduction across the MMA rows.
- `scale_apply_exp2(scores, row_max, softmax_scale_log2)`: `scores = exp2(scores * scale_log2 - row_max * scale_log2)`. The file comment explains that the log2 form lets the compiler fold the scale and the subtraction into one FMA.
- `reduce_sum<zero_init>`: the row sum.
- `max_scale_exp2_sum`: the combined update used when the maximum changes.
- `Softmax<kNRows>`: a small struct holding `row_max` and `row_sum` with two methods.
  - `softmax_rescale_o<Is_first, Check_inf>`: update the maximum, rescale the O accumulator, exponentiate, accumulate the sum. `Check_inf` maps `-inf` to 0.
  - `normalize_softmax_lse<Is_dropout, Split>`: all-reduce the row sum across the quad, compute `lse = row_max * softmax_scale + log(sum)`, and scale O by `1/sum`. A zero or NaN sum becomes 1 for the scale, and the LSE becomes `-inf` in the split case and `+inf` otherwise.

That last special case is a real edge: an entirely masked row has sum 0, and the code chooses the LSE sign so the combine kernel does the right thing.

### 5. Masking

`mask.h` mirrors the softmax in style:

- `apply_mask(tensor, max_seqlen_k, col_idx_offset)` masks columns past the sequence length.
- `apply_mask_local(tensor, col_idx_offset, window_left, window_right, max_seqlen_k, max_seqlen_q, head_idx, batch_idx, alibi_slope)` applies the window, with `HasWSLeft` as a template parameter.
- `apply_mask_causal(tensor, col_idx_offset, max_seqlen_k, m_block, n_block, ...)` applies the diagonal.
- `apply_mask_causal_w_idx` does the same when the tensor carries its own coordinates.
- `Mask<Is_causal, Is_local, Has_alibi>` bundles them into one callable chosen at compile time.

Every combination is a template parameter, so a causal local kernel with ALiBi has no runtime branches in its inner loop.

### 6. Backward: one column block

`compute_dq_dk_dv_1colblock(params, bidb, bidh, n_block)` fixes a KV block and walks Q blocks, the transpose of the forward's orientation, for the reason in §03: dK and dV accumulate per KV block, and dQ accumulates across them.

The backward runs the same five GEMMs as the FA4 backward (§03), with the preprocess computing `D = rowsum(dO * O)` in `flash_bwd_preprocess_kernel.h`. `compute_dq_dk_dv_seqk_parallel` is the split variant.

`flash_bwd_launch_template.h` launches more than the main kernel:

| Kernel | Purpose |
|---|---|
| `flash_bwd_dot_do_o_kernel` | Preprocess: `D = rowsum(dO * O)`, with `Clear_dQaccum` as a template flag. |
| `flash_bwd_clear_dkvaccum_kernel` | Zero the dK/dV accumulators. |
| The main `flash_bwd_kernel` | The five GEMMs. |
| `flash_bwd_convert_dq_kernel` | FP32 dQ accumulation to output dtype, with `nsplits`. |
| `flash_bwd_convert_dkv_kernel` | FP32 dK/dV accumulation to output dtype. |

This is the same three-phase structure as FA4 (§03): preprocess, main, postprocess.

### 7. The parameter structs

`flash.h` defines the ABI between the Python extension and the kernels:

- `Qkv_params`: pointers and strides for Q, K, V, the batch/head/row strides, and the head count.
- `Flash_fwd_params`: adds O, LSE, the softmax scale, the window, dropout, ALiBi, the accumulators, split-KV fields, and the `set_params` functions that fill them from Python.
- `Flash_bwd_params`: adds dO, dQ, dK, dV, the dQ accumulation buffer, the deterministic flag, and the preprocess fields.

The `run_mha_fwd_<T, Headdim, Is_causal>` and `run_mha_bwd_<...>` declarations at the bottom are the entry points the generated `.cu` files define.

### 8. The rest of the directory

`utils.h` holds the CUTE glue: `convert_layout_acc_rowcol`, tiled copy helpers, and predicates. `block_info.h` computes the KV block range. `dropout.h` applies the dropout mask from the Philox generator in `philox.cuh`. `alibi.h` adds the ALiBi slope to the scores. `rotary.h` applies rotary embeddings. `static_switch.h` defines the macros that turn a runtime boolean into a template argument.

## Key data structures

| Structure | Where | Main fields |
|---|---|---|
| `Qkv_params` | `flash.h` | Q/K/V pointers, strides, head count |
| `Flash_fwd_params` | `flash.h` | The above plus O, LSE, scale, window, dropout, ALiBi, split fields |
| `Flash_bwd_params` | `flash.h` | The above plus dO, dQ, dK, dV, dQaccum, deterministic |
| `Flash_kernel_traits` | `kernel_traits.h` | SMEM layouts, TileShape, TiledMma, TiledCopy, thread count |
| `Flash_fwd_kernel_traits` | `kernel_traits.h` | The above plus `Is_Q_in_regs`, `Share_Q_K_smem` |
| `Flash_bwd_kernel_traits` | `kernel_traits.h` | The backward's layouts and copies |
| `Softmax<kNRows>` | `softmax.h` | `row_max`, `row_sum` fragments |

## Pseudocode

Simplified from `compute_attn_1rowblock`:

```cpp
for each m_block of (batch, head):
    load Q tile into registers or smem
    row_max = -inf; row_sum = 0; acc_O = 0
    for n_block in kv_blocks_for(m_block):          // block_info.h
        load K tile, V tile
        acc_S = Q @ K.T                             // MMA
        apply_mask(acc_S, ...)                     // causal / local / seqlen
        softmax_rescale_o</*Is_first=*/false>(acc_S, acc_O, scale_log2)
        acc_O += P @ V                             // MMA, P from acc_S
    lse = normalize_softmax_lse(acc_O, softmax_scale)
    store O, lse
```

Simplified from the backward launch:

```cpp
flash_bwd_dot_do_o_kernel<<<...>>>(params);          // D = rowsum(dO * O)
flash_bwd_clear_dkvaccum_kernel<<<...>>>(params);
flash_bwd_kernel<<<...>>>(params);                   // S, dP, dV, dK, dQ
flash_bwd_convert_dq_kernel<<<...>>>(params, nsplits);
flash_bwd_convert_dkv_kernel<<<...>>>(params);
```

## Knobs

| Knob | Where it is read | Effect |
|---|---|---|
| `kHeadDim`, `kBlockM`, `kBlockN`, `kNWarps` | `kernel_traits.h`, launch template | Tile and warp count; chosen per head dim. |
| `Is_Q_in_regs`, `Share_Q_K_smem` | `Flash_fwd_kernel_traits` | Register/smem budget trade. |
| `Is_causal`, `Is_local`, `Has_alibi`, `Is_dropout` | template parameters | Compile-time mask and feature switches. |
| `Is_even_MN`, `Is_even_K` | template parameters | Skip bounds checks when shapes divide evenly. |
| `num_splits` | runtime + launch template | Split-KV. |
| `deterministic` | `Flash_bwd_params` | Deterministic dQ accumulation. |
| `window_size_left/right` | params | Local attention. |
| `softcap` | params | Score soft cap. |

## How it connects

- **From §01**: the FA2 Python front end (`flash_attn/flash_attn_interface.py`) is what calls these kernels.
- **From §03**: the FA2 backward and the FA4 backward implement the same five GEMMs with different hardware.
- **From §04**: `softmax.h` and `mask.h` are the FA2 versions of the same math FA4 does in `softmax.py` and `mask.py`.
- **From §05**: the split-KV combine here is the same LSE merge as FA4's `flash_attn_combine`.
- **From §10**: the Hopper kernels replace this path on SM90, and this code still covers SM80.

## Not confirmed

- We did not build the extension; the template instantiations and the dispatch are read from the source and `generate_kernels.py`.
- Which shapes are compiled for a given wheel is a build decision, not a source fact.
- The exact tile choice per head dim is in `flash_fwd_launch_template.h`; this section describes the mechanism, not every entry.
