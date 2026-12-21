# 14. The whole source tree

> Scope: the entire FlashAttention repository at commit `0d03763` (`0d0376354223f4be5ce48fb373f44753164431f9`, 17 Dec 2026). Counts are file and line counts measured in that checkout, excluding `.git`.

## In one picture

```mermaid
flowchart TD
    ROOT["flash-attention @ 0d03763"]
    ROOT --> PKG["flash_attn/<br/>the Python package"]
    ROOT --> CSRC["csrc/<br/>C++/CUDA extensions"]
    ROOT --> HOP["hopper/<br/>FA3, SM90"]
    ROOT --> TST["tests/<br/>85 files, 49.8k py lines"]
    ROOT --> TRN["training/<br/>example trainer"]
    ROOT --> BEN["benchmarks/"]
    ROOT --> EX["examples/"]
    ROOT --> TOOLS["tools/, AI/, assets/"]
    ROOT --> META["README.md, usage.md, setup.py, Makefile, AGENTS.md, LICENSE"]
    PKG --> CUTE["cute/<br/>FA4 in CuTe DSL"]
    PKG --> MOD["modules/, layers/, models/"]
    PKG --> OPS["ops/, ops/triton/"]
    PKG --> UT["utils/, losses/"]
    CSRC --> FA2["flash_attn/src/<br/>FA2 kernels"]
    CSRC --> LN["layer_norm/"]
    CSRC --> FD["fused_dense_lib/"]
    CSRC --> CK["flash_attn_ck/"]
    HOP --> FA3["FA3 kernels and flash_api.cpp"]
```

The repository is three implementations of one algorithm in three languages, plus the Python package that wraps them, plus the tests, training code and benchmarks that exercise them.

## What this part does

This section is the map. It answers: given a question about FlashAttention, which directory do I open? It gives the size of each area so you know what is a small shim and what is a large project, and it points back to the section that reads each area in detail.

## The top level

| Entry | Kind | Notes |
|---|---|---|
| `flash_attn/` | Directory | The installable Python package. 116 files, 109 Python, 82,713 Python lines. |
| `csrc/` | Directory | C++/CUDA sources for the FA2 extension and the fused ops. 197 files, 192 C++/CUDA, 16,373 lines. |
| `hopper/` | Directory | The FA3 implementation and its build. 507 files, 488 C++/CUDA (20,972 lines), 19 Python (7,959 lines). |
| `tests/` | Directory | 85 files, 84 Python, 49,836 lines. |
| `training/` | Directory | An example training stack: 145 files, 37 Python, 4,051 lines, plus configs. |
| `benchmarks/` | Directory | 13 files, 12 Python, 4,035 lines, plus configs. |
| `examples/` | Directory | One entry (`inference/`). |
| `tools/` | Directory | 3 Python files, 818 lines (CI helpers, SASS diff). |
| `AI/` | Directory | Agent notes and debug write-ups, 3 Python scripts (554 lines) and a set of markdown documents. |
| `assets/` | Directory | 17 files: images and diagrams for the README and docs. |
| `third_party/` | Directory | Vendored dependencies (`aiter`). |
| `README.md`, `usage.md` | Files | Overview and usage. |
| `setup.py`, `Makefile`, `MANIFEST.in` | Files | Build. |
| `AGENTS.md`, `CLAUDE.md` | Files | Instructions for coding agents working in the repo. |
| `AUTHORS`, `LICENSE` | Files | Credits and the BSD-3-Clause license. |

Totals: 1,120 files, 271 Python files, 151,251 Python lines.

## flash_attn/ the package

| Path | Files | Python lines | What it is | Section |
|---|---|---|---|---|
| `flash_attn/cute/` | 66 | 66,726 | FA4, the CuTe DSL kernels | §01-§08 |
| `flash_attn/cute/flash_fwd_sm100.py` | 1 | part of the above | The dense SM100 forward | §02 |
| `flash_attn/cute/flash_bwd_sm100.py` | 1 | part of the above | The dense SM100 backward | §03 |
| `flash_attn/cute/flash_*_mla_*.py` | 7 | 16,468 | The MLA forward and backward | §08 |
| `flash_attn/cute/softmax.py`, `mask.py`, `seqlen_info.py`, `block_info.py` | 4 | 2,280 | Softmax, masks, sequence and block bounds | §04 |
| `flash_attn/cute/pipeline.py`, `tile_scheduler.py`, `prepare_scheduler.py` | 3 | 2,604 | Pipelines and scheduling | §05 |
| `flash_attn/cute/mma_sm100_desc.py`, `blackwell_helpers.py`, `blockscaled_utils.py` | 3 | 1,836 | Blackwell descriptors and PTX | §06 |
| `flash_attn/cute/paged_kv.py`, `pack_gqa.py`, `flash_fwd_decode_sm100.py`, `flash_fwd_hd512_sm100.py` | 4 | 4,402 | Paged KV, decode, GQA packing, hd512 | §07 |
| `flash_attn/cute/block_sparsity.py`, `block_sparse_utils.py`, `compute_block_sparsity.py`, `cu_blocks_kernel.py` | 4 | 3,388 | Block sparsity | §12 |
| `flash_attn/cute/interface.py`, `config.py` | 2 | large | The front door and the heuristic selector | §01 |
| `flash_attn/flash_attn_interface.py` | 1 | — | The FA2 Python API | §01, §09 |
| `flash_attn/flash_attn_triton.py`, `flash_attn_triton_og.py` | 2 | 1,525 | Triton attention | §11 |
| `flash_attn/ops/triton/` | 8 | 2,788 | Fused norm, linear, cross entropy, rotary, MLP | §11 |
| `flash_attn/modules/` | 5 | 1,797 | MHA, Block, MLP, embeddings | §13 |
| `flash_attn/layers/` | 3 | 549 | Rotary, patch embed | §13 |
| `flash_attn/models/` | 11 | 3,673 | GPT, BERT, ViT and checkpoint remaps | §13 |
| `flash_attn/ops/` (non-Triton) | 5 | 1,797 | Fused dense, layer norm, RMS norm, activations | §13 |
| `flash_attn/utils/` | 8 | 1,509 | Generation, testing, benchmark, distributed, pretrained, torch, library | §11 |
| `flash_attn/losses/` | 2 | 85 | The cross-entropy wrapper | §11 |

The package's center of gravity is `flash_attn/cute/`: 60 Python files and 66,726 lines, about 80% of all Python lines in the package. Within it, MLA alone is 16,468 lines.

## csrc/ the C++/CUDA extensions

| Path | C++/CUDA files | Lines | What it is | Section |
|---|---|---|---|---|
| `csrc/flash_attn/` | 116 | 8,048 | The FA2 extension | §09 |
| `csrc/flash_attn/src/` | 115 | 6,493 | The FA2 kernels, launch templates, generated `.cu` files | §09 |
| `csrc/layer_norm/` | 65 | 4,578 | Fused layer norm | §13 |
| `csrc/fused_dense_lib/` | 2 | 930 | Fused dense linear | §13 |
| `csrc/flash_attn_ck/` | 9 | 2,817 | A Composable Kernel (AMD) backend | §11 |

`csrc/flash_attn/src/` is the classic implementation: `flash_fwd_kernel.h` (1,306 lines), `flash_bwd_kernel.h` (841), the launch templates, and the generated per-shape `.cu` files (§09). The `flash_attn_ck` directory is the AMD-oriented Composable Kernel path.

## hopper/ FA3

| Path | Files | Lines | What it is | Section |
|---|---|---|---|---|
| `hopper/` C++/CUDA | 488 | 20,972 | FA3 kernels, launch templates, `flash_api.cpp`, the build | §10 |
| `hopper/*.py` | 19 | 7,959 | Python interface, benchmarks, tests, `setup.py`, `generate_kernels.py` | §10, §01 |
| `hopper/mainloop_*_sm90_tma_gmma_ws.hpp` | 2 | 2,810 | Forward and backward mainloops | §10 |
| `hopper/epilogue_{fwd,bwd}.hpp` | 2 | 1,021 | Epilogues | §10 |
| `hopper/tile_scheduler.hpp` | 1 | 817 | Hopper schedulers | §05, §10 |
| `hopper/flash_api.cpp`, `flash_api_stable.cpp` | 2 | 3,763 | The C++ entry points | §10 |
| `hopper/flash_attn_3/`, `hopper/instantiations/` | — | — | The Python package wrapper and generated instantiations | §10 |

The file count is large mostly because of generated instantiations: 488 C++/CUDA files for about 21k lines means many small translation units.

## tests/

| Path | Python files | Lines |
|---|---|---|
| `tests/cute/` | 54 | 34,964 |
| `tests/` elsewhere | 30 | 14,872 |
| Total | 84 | 49,836 |

The tests are a third of the repository's Python lines. `tests/cute/` alone is bigger than the entire `hopper/` Python. Test files are named after the feature they cover: `test_flash_attn.py`, `test_flash_attn_varlen.py`, `test_flash_attn_paged.py`, `test_flash_attn_mla.py`, `test_block_sparsity.py`, `test_mask_mod.py`, `test_score_mod.py`, `test_mxfp8_*.py`, `test_swapab_config.py`, `test_clc_fuzz.py`, and so on. `eager_reference.py` holds the reference implementation, and `mask_mod_definitions.py` / `score_mod_definitions.py` hold the mask and score functions the tests share.

If you want to know whether a feature is real, the test directory is the evidence.

## training/ and benchmarks/

`training/` is an example training stack: 37 Python files (4,051 lines), a `src/` package, configs and tests. It is not the FlashAttention kernel; it is a demonstration of using the package in a real training loop.

`benchmarks/` is 12 Python files (4,035 lines) plus configs: the scripts that measure throughput and compare kernels.

## AI/ and assets/

`AI/` holds agent-facing documentation: debug methodology, SASS analyses, notes on specific features (`SPARSE_MLA_1CTA.md`, `SPARSE_MLA_64H.md`, `SM90_R2P_MASKING_SASS.md`, `RACECHECK_TMA_HAZARD.md`), and small scripts (`parse_clc_log.py`, `sass_diff.py`, racecheck reproductions). The kernel files reference these documents, for example the MLA forward header's note that the two-phase SS QK path was slower, pointing to `AI/SPARSE_MLA_1CTA.md`. They are worth reading alongside the code.

`assets/` holds the README images.

## Where to look for what

| Question | Open |
|---|---|
| How does a user call become a kernel? | `flash_attn/cute/interface.py` (§01) |
| How does the SM100 forward work? | `flash_attn/cute/flash_fwd_sm100.py` (§02) |
| How does the backward work? | `flash_attn/cute/flash_bwd_sm100.py` (§03) |
| How is the mask applied? | `flash_attn/cute/mask.py` (§04) |
| Which tile runs where? | `flash_attn/cute/tile_scheduler.py` (§05) |
| What does this descriptor bit mean? | `flash_attn/cute/mma_sm100_desc.py` (§06) |
| How is paged KV read? | `flash_attn/cute/paged_kv.py` (§07) |
| How is MLA absorbed? | `flash_attn/cute/flash_fwd_mla_1cta_sm100.py` header and §08 |
| How did the classic CUDA kernel work? | `csrc/flash_attn/src/` (§09) |
| How does Hopper differ? | `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` (§10) |
| Is there a readable reference? | `flash_attn/flash_attn_triton.py` (§11) |
| How does block sparsity work? | `flash_attn/cute/block_sparse_utils.py` (§12) |
| How do I build a model around it? | `flash_attn/modules/mha.py` (§13) |

## Key data structures

This section maps files, not types. The types are indexed by the section that reads them:

| Type | Section |
|---|---|
| `FwdConfig`, `MlaFwdConfig`, `BwdConfig` | §01 |
| `SoftmaxSm100`, `AttentionMask`, `SeqlenInfoQK`, `BlockInfo` | §04 |
| `WorkTileInfo`, pipeline states | §05 |
| `CtaSchedule`, `AccumTileOrder` | §03 |
| `PagedKVManager`, `PackGQA` | §07 |
| `BlockSparseTensorsTorch` | §12 |
| `MHA`, `Block` | §13 |

## Pseudocode

There is no pseudocode for a map. The one algorithm worth stating is how to read the repo:

```text
question about behavior
  -> find the file in the package that owns the feature (this section)
  -> read the header comment and the class docstring first
  -> read the assertions; they state the invariants
  -> read the test with the same name in tests/
  -> only then read the loop body
```

The header comments in this repo are unusually informative. Several sections of this guide are built directly from them, and they say so.

## Knobs

The repository-wide build knobs:

| Knob | Where | Effect |
|---|---|---|
| `FLASH_ATTENTION_ARCH` | FA4 interface | Override kernel selection. |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | FA3 interface, setup | Triton AMD path. |
| `FLASH_ATTENTION_FORCE_BUILD`, `FLASH_ATTENTION_SKIP_CUDA_BUILD` | `setup.py` | Force or skip compilation of the FA2 extension. |
| `FLASH_ATTENTION_CUDA_ARCHS` / arch list | `setup.py`, `hopper/setup.py` | Target architectures. |
| `FLASH_ATTENTION_DISABLE_*` flags | `csrc` build | Turn off optional FA2 features to cut compile time. |

## How it connects

This section is the index for §01 through §13. Each earlier section names its files, and this section puts those files back into one tree with sizes.

## Not confirmed

- The line counts are exact for this checkout but change with the commit; they are here to show proportion, not as a permanent fact.
- `third_party/aiter` is vendored code with its own license, not read in this guide.
- The `training/` and `benchmarks/` scripts were not run.
