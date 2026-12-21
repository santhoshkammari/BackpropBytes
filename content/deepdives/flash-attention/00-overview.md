# FlashAttention from its source code

> Source: FlashAttention `main` at commit `0d03763` (`0d0376354223f4be5ce48fb373f44753164431f9`, 17 Dec 2026). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the FlashAttention repo and measured every folder.
2. We cut the code into 14 subsystems, from the public API down to the Hopper and Ampere kernels.
3. One writer took each subsystem, read the code, and wrote one section.
4. A final section maps the whole source tree.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What FlashAttention is, in one line

FlashAttention is an exact attention kernel that never writes the full score matrix to GPU memory: it tiles Q, K and V, keeps a running softmax maximum and sum, and rescales the output as it goes.

## The big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **Tiling with online softmax** | Process one Q tile against K/V tiles. After each tile, update the row maximum, rescale the old output, and add the new tile's contribution. The final result equals a full softmax. | §04, §09 |
| **Never materialize S or P** | The score tile lives in registers or TMEM. The probability tile is consumed by the next MMA. Only the output and the log-sum-exp (LSE) go back to global memory. | §02, §09 |
| **One repo, four kernel families** | The same tree holds FA4 (CuTe DSL Python for SM90/SM100/SM120), FA3 (Hopper C++/CuTe), FA2 (Ampere C++/CUDA), and legacy Triton kernels. They share a Python front end, not one kernel. | §01, §09, §10, §11 |
| **Warp specialization** | Different warps do different jobs at the same time: load, MMA, softmax, correction, epilogue, scheduling. They pass data through shared memory and mbarrier pipelines. | §02, §05, §10 |
| **Tensor memory (TMEM)** | On Blackwell, the MMA accumulator and the score/probability tiles live in TMEM, not in registers. Only the softmax warps read and write it. | §02, §06 |
| **Pack GQA** | Instead of looping over query heads that share a KV head, the kernel folds those query heads into the M dimension of one tile. | §07 |
| **Paged KV** | The KV cache is a pool of fixed-size pages. A page table maps a logical token to a physical page and an offset inside it. | §07 |
| **Block sparsity** | A mask function is turned into lists of full and partial KV blocks. The kernel loads only those blocks. | §12 |
| **Separate forward and backward kernels** | The backward pass recomputes the score tile and runs five GEMMs: S, dP, dV, dK, dQ. It does not store P. | §03 |

## The whole system in one picture

```mermaid
flowchart TD
    U["User code"] --> API["Python API: flash_attn_func, flash_attn_varlen_func"]
    API --> DISP["Dispatch in interface.py"]
    DISP --> CFG["Config selection in config.py"]
    CFG --> FWD["Forward kernel"]
    CFG --> BWD["Backward kernel"]
    FWD --> FA4["FA4 CuTe DSL: SM90, SM100, SM120"]
    FWD --> FA3["FA3 Hopper C++"]
    FWD --> FA2["FA2 Ampere C++"]
    FWD --> TRI["Legacy Triton"]
    BWD --> FA4
    BWD --> FA3
    BWD --> FA2
    FA4 --> Sched["Tile scheduler and pipelines"]
    FA4 --> Soft["Softmax and mask"]
    FA4 --> Mla["MLA path"]
    FA4 --> Paged["Paged KV and decode"]
    FA4 --> Sparse["Block sparsity"]
    FA3 --> Hopper["Hopper mainloop and epilogue"]
    FA2 --> Ampere["Ampere kernel and launch templates"]
    API --> Layers["modules and models: MHA, GPT, BERT, ViT"]
    Layers --> API
```

**How to read it.** A user call enters one of the Python front ends. `interface.py` chooses an architecture and a kernel family, and `config.py` chooses tile sizes, stages, splits and scheduler. The kernel reads Q, K and V, writes O and LSE, and the autograd wrapper saves what the backward needs. The same front end also serves the module layer (`MHA`, `SelfAttention`) and the example models.

## Life of one request

This is the path for a dense, variable-length forward on an SM100 GPU. Other paths differ in details, not in shape.

```mermaid
sequenceDiagram
    participant U as User
    participant API as flash_attn_varlen_func
    participant IF as _flash_attn_fwd
    participant CFG as select_fwd_config
    participant K as FA4 kernel
    participant C as Combine kernel
    U->>API: q, k, v, cu_seqlens, max lengths
    API->>IF: normalize, validate, choose autograd or inference
    IF->>CFG: host metadata, head dims, SM count, flags
    CFG-->>IF: FwdConfig: tile, stages, splits, scheduler
    IF->>K: launch with tensors and config
    K-->>IF: out, lse per split
    alt num_splits greater than 1
        IF->>C: combine partial O and LSE
        C-->>IF: final out and lse
    end
    IF-->>API: out, lse
    API-->>U: out, lse
```

Two things surprise people. First, the split-KV path writes several partial outputs and then runs a separate combine kernel. Second, the backward is not launched by the same kernel: `FlashAttnFunc.backward` calls `_flash_attn_bwd`, which runs a preprocess kernel, the main backward kernel, and a postprocess kernel.

## One main-loop step

This is the heart of the forward kernel, simplified from `flash_attn/cute/flash_fwd.py` (`compute_one_n_block`) and `softmax.py` (`Softmax.online_softmax`).

```python
# One Q tile is fixed. Walk the KV blocks in reverse.
row_max = -inf
row_sum = 0
acc_O = zeros(tile_m, head_dim_v)

for n_block in reversed(range(n_block_min, n_block_max)):
    K_tile, V_tile = load_kv(n_block)          # TMA or cp.async
    S = Q @ K_tile.T                           # MMA, FP32 accumulator
    S = S * softmax_scale_log2
    apply_mask(S, n_block)                    # causal, local, seqlen, mask_mod
    if first_block:
        row_max_new = row_max(S)
        P = exp2(S - row_max_new)
        row_sum = row_sum(P)
    else:
        row_max_new = max(row_max, row_max(S))
        scale = exp2((row_max - row_max_new) * softmax_scale_log2)
        row_sum = row_sum * scale + row_sum(exp2(S - row_max_new))
        acc_O = acc_O * scale
        row_max = row_max_new
    acc_O += P @ V_tile                      # MMA, P in the input dtype
return acc_O / row_sum, row_max + log2(row_sum) / log2(e)
```

Real kernels split this across warps. On SM100, the MMA warp issues the tensor-core instructions, two softmax warp groups work on alternating stages, and a correction warp group rescales the output and writes the epilogue. The scheduler decides which Q tile each CTA gets.

## The kernel families

| Family | Where it lives | Language | Target | Role |
| - | - | - | - | - |
| **FA4** | `flash_attn/cute/` | Python on CuTe DSL | SM90, SM100, SM110, SM120 | Current main path: dense, varlen, paged, decode, MLA, block-sparse, block-scaled |
| **FA3** | `hopper/` | C++ with CUTLASS/CuTe | SM90 Hopper | Hopper warp-specialized kernels, FP8, paged KV, split-KV |
| **FA2** | `csrc/flash_attn/src/` | C++/CUDA with CUTE | SM80 Ampere, some SM90 | The classic FlashAttention-2 forward and backward |
| **Triton** | `flash_attn/flash_attn_triton*.py`, `flash_attn/ops/triton/` | Python/Triton | Portable | Reference attention plus fused layer norm, rotary, linear and cross entropy |

The Python API is shared in name, not in code. `flash_attn/flash_attn_interface.py` is the FA2 front end, `hopper/flash_attn_interface.py` is the FA3 front end, and `flash_attn/cute/interface.py` is the FA4 front end. A package install exposes whichever one it built.

## Section map

| Section | Question it answers | Main folders |
| - | - | - |
| §01 | How does a user call become a kernel launch? | `flash_attn/cute/interface.py`, `config.py`, FA2/FA3 Python front ends |
| §02 | How does the FA4 forward kernel work on SM100? | `flash_fwd.py`, `flash_fwd_sm100.py` |
| §03 | How does the FA4 backward kernel work on SM100? | `flash_bwd.py`, `flash_bwd_sm100.py`, pre/postprocess |
| §04 | How are softmax and masks computed? | `softmax.py`, `mask.py`, `seqlen_info.py`, `block_info.py` |
| §05 | How is work scheduled and pipelined? | `pipeline.py`, `tile_scheduler.py`, `prepare_scheduler.py` |
| §06 | Which Blackwell hardware features does the code use? | `mma_sm100_desc.py`, `blackwell_helpers.py`, `blockscaled_utils.py` |
| §07 | How do paged KV, decode and GQA work? | `paged_kv.py`, `pack_gqa.py`, `flash_fwd_decode_sm100.py` |
| §08 | How does MLA differ from standard attention? | `flash_*_mla_*_sm100.py` |
| §09 | How does the original CUDA kernel work? | `csrc/flash_attn/src/` |
| §10 | How does the Hopper kernel work? | `hopper/` |
| §11 | What remains in Triton and legacy code? | `flash_attn/flash_attn_triton*.py`, `flash_attn/ops/triton/` |
| §12 | How does block sparsity work? | `block_sparsity.py`, `block_sparse_utils.py`, `compute_block_sparsity.py` |
| §13 | What sits above the kernel: modules, layers, models? | `flash_attn/modules/`, `layers/`, `ops/`, `models/` |
| §14 | Where is everything in the tree? | whole repo |

## Facts older posts get wrong

- **"FlashAttention is one CUDA kernel."** At this commit the repo has four kernel families in four languages. The Python package `flash_attn/cute/` alone has 60 files and 66,726 lines. §14
- **"The softmax uses `exp`."** The kernels use `exp2` with a pre-scaled `softmax_scale_log2 = softmax_scale * log2(e)`. FA2's `softmax.h` says this lets the compiler use one FMA. §04, §09
- **"Every KV block rescales the output."** FA4's SM100 softmax has a `rescale_threshold`: if the new maximum is close enough to the old one, it keeps the old maximum and the scale stays 1.0. §04
- **"Causal masking is elementwise."** On the tensor-core path, FA4 builds a 32-bit R2P bitmask per 32-column chunk (`mask.py`). §04
- **"P is written to shared memory, then read back."** On SM100, S and P live in TMEM and the PV MMA consumes P from TMEM. Some layouts do stage P in shared memory, but that is a layout choice, not the algorithm. §02, §03
- **"The backward is two GEMMs."** The SM100 backward runs five: S = K Qᵀ, dP = V dOᵀ, dV = Pᵀ dO, dK = dSᵀ Q, dQ = dS K. §03
- **"GQA is a loop over query heads."** Pack GQA folds `qhead_per_kvhead` query heads into the M dimension of one tile (`pack_gqa.py`). §07
- **"Paged KV needs a separate attention kernel."** In FA4 the page table is resolved inside the K/V load path (`paged_kv.py`). §07
- **"MLA is just attention with a bigger head dimension."** MLA has a Qv operand and a 512-wide value path; the forward runs QK and QvV as separate MMAs, and the backward has separate dQ/dQv and dK kernels. §08
- **"Head dimension 256 always works."** The SM100 interface allows standard head dims up to 128, the DeepSeek shape (192, 128), and a special (256, 256) path. Other shapes assert. §01, §02
- **"Block sparsity just skips blocks."** The kernel handles partial and full block lists, empty tiles, and an mbarrier contract between softmax and correction warps. §12

## Glossary

| Term | Meaning |
| - | - |
| **Q, K, V, O** | Query, key, value and output tensors. |
| **S, P** | Score tile `Q Kᵀ` and probability tile `softmax(S)`. |
| **LSE** | Log-sum-exp per query row: `max + log(sum(exp(x - max)))`. It lets a split or a backward reconstruct the softmax. |
| **Tile (block)** | A small rectangle of a matrix, sized to fit shared memory, TMEM or registers. |
| **MMA** | Matrix multiply-accumulate, done by tensor cores. |
| **WGMMA / UMMA** | Warp-group MMA on Hopper / tcgen05 MMA on Blackwell. |
| **TMEM** | Tensor memory on Blackwell, a per-CTA on-chip buffer for MMA accumulators. |
| **TMA** | Tensor Memory Accelerator: hardware copy from global to shared memory with a descriptor. |
| **mbarrier** | Hardware barrier with a phase bit, used by the pipelines. |
| **Warp specialization** | Giving different warps different roles instead of running the same code on all warps. |
| **Varlen** | A batch whose sequences have different lengths, packed into one token axis with `cu_seqlens`. |
| **GQA / MQA** | Grouped-query / multi-query attention: fewer KV heads than query heads. |
| **Pack GQA** | Folding the query heads of one KV head into the M dimension. |
| **Paged KV** | KV cache stored as fixed-size pages plus a page table. |
| **Split-KV** | Cutting the KV axis into splits, running them in parallel, then combining with LSE. |
| **MLA** | Multi-head latent attention, the DeepSeek low-rank attention shape. |
| **CLC** | Cluster launch control, a Blackwell hardware scheduler the code can use. |
| **R2P** | Register-to-PTX mask path: build a bitmask and use it to mask a chunk of columns. |
