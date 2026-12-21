# 15. The full llama.cpp source tree

> Source: llama.cpp commit 6a72ead. Counts are source files and lines, measured with find and wc.

## How to read this tree

Each line below is one folder or one file. The text after `#` says what it does, in a few words.
`→ §05` means section 05 of this guide explains that part in depth.

`[N files, L lines]` gives the number of source files in that folder and their total lines,
counting every level below it. "Source files" means files ending in
`.c .cpp .h .hpp .cu .cuh .m .mm .py`. A folder that holds only Markdown, JSON, shell or
GGUF data shows no count, or a count of 0. I measured each number in the clone:

```sh
find <dir> -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' ... \) | wc -l
find <dir> -type f \( ... \) -print0 | xargs -0 cat | wc -l
```

Huge leaf folders (198 model files, 231 CUDA sources, 312 OpenCL kernels) show a count and
a few sample names, not every file.

Read the tree top to bottom as one request: a program calls the `src/` API, `common/` and
`tools/server` wrap it, `src/llama-context.cpp` builds a graph, `src/llama-graph.cpp` and
`src/models/` fill it, and `ggml` runs it, first in the generic core, then in one CPU or GPU kernel.

```mermaid
flowchart LR
  A["tools/server, tools/cli, common"] --> B["src/llama.cpp: C API"]
  B --> C["src/llama-context.cpp"]
  C --> D["src/llama-graph.cpp and src/models/"]
  D --> E["ggml/src/ggml.c: tensor ops"]
  E --> F["ggml-cpu kernel"]
  E --> G["ggml-cuda or another GPU backend"]
```

The folders I measured hold 2,164 source files and 1,268,427 lines. `ggml/` is 44% of the
lines, `src/` is 11%, and `tools/` is 10%.

## Repository top level

```text
llama.cpp/                                                # repository root, commit 6a72ead
├── include/              [2 files, 1,822 lines]          # public C and C++ API headers          → §01
├── src/                  [267 files, 137,556 lines]      # the llama library                    → §03
├── ggml/                 [1,187 files, 558,403 lines]    # tensor library and all backends      → §05
├── common/               [101 files, 49,714 lines]       # shared helper code for the tools     → §01
├── tools/                [229 files, 122,779 lines]      # server, CLI, quantize, mtmd, bench   → §11
├── tests/                [102 files, 92,075 lines]       # unit tests and backend tests
├── examples/             [49 files, 16,499 lines]        # small example programs
├── conversion/           [142 files, 35,733 lines]       # Hugging Face to GGUF converters      → §13
├── gguf-py/              [25 files, 22,074 lines]        # Python GGUF reader and writer        → §02
├── scripts/              [35 files, 16,344 lines]        # build, release, download helpers
├── vendor/               [20 files, 214,138 lines]       # bundled third-party code
├── app/                  [3 files, 806 lines]            # one unified `llama` binary           → §01
├── pocs/                 [2 files, 484 lines]            # small proofs of concept (vdot)
├── docs/                 [56 .md files]                  # project documentation
├── models/               [87 .jinja, 19 .gguf]           # chat templates and test models       → §10
├── grammars/             [8 .gbnf files]                 # example grammars                     → §09
├── benches/              [7 files]                       # benchmark notes (DGX Spark, M2 Ultra)
├── ci/                   [3 files]                       # CI notes
├── ui/                   [859 .ts, 659 .svelte]          # web chat UI served by llama-server    → §11
├── media/                # logo and images
├── licenses/             # license texts for bundled code
├── requirements/         # pip requirement files, one per script
├── cmake/                # CMake modules, toolchain files, llama-config.cmake.in
├── skills/               # agent skills: add-new-model, code-review, slice-model, ui-demo, ...
├── .github/              # CI workflows
├── .devops/              # container and nix packaging
├── .pi/, .gemini/        # agent instruction folders
├── CMakeLists.txt        # the top-level build
├── Makefile              # stub: it stops and says the build moved to CMake
├── convert_hf_to_gguf.py           [345 lines]           # main HF converter entry             → §13
├── convert_hf_to_gguf_update.py    [528 lines]           # refresh the converter registry      → §13
├── convert_llama_ggml_to_gguf.py   [450 lines]           # old ggml files to GGUF              → §13
├── convert_lora_to_gguf.py         [550 lines]           # LoRA adapter to GGUF               → §14
├── README.md, CONTRIBUTING.md, AGENTS.md, SECURITY.md, AUTHORS, LICENSE
└── build-xcframework.sh                                  # Apple XCFramework build
```

`CMakeLists.txt` adds the folders in this order: `ggml`, `src`, `vendor`, `common`, `tests`,
`examples`, `pocs`, `tools`, `app`, and `tools/mtmd` when `LLAMA_BUILD_MTMD` is on.
Options such as `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_TOOLS`, `LLAMA_BUILD_EXAMPLES`,
`LLAMA_BUILD_SERVER`, `LLAMA_BUILD_APP` and `LLAMA_BUILD_UI` decide which of them are built.
The `Makefile` is no longer a build system: it prints an error that the build changed to CMake.

## The llama library: src/

The library is split in three places:

- `include/` is the public API. `llama.h` (1,787 lines) declares every `llama_*` C function,
  every public enum and the opaque `llama_model`, `llama_context` and `llama_vocab` types.
  `llama-cpp.h` (35 lines) adds C++ `std::unique_ptr` wrappers for them.
- `src/` is the implementation. `src/llama.cpp` (614 lines) defines the C functions from
  `llama.h`. The other files hold the real objects: model, context, graph, memory, sampler.
- `src/models/` is one `.cpp` file per supported architecture. `src/CMakeLists.txt` picks
  them up with `file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")`.

```text
src/                                                      [267 files, 137,556 lines]
│
├── API and plumbing
│   ├── llama.cpp                     [614]   # C API entry points (llama_load_model_from_file, llama_decode, ...) → §01
│   ├── llama-impl.cpp                [203]   # logging, GGML_ABORT helpers, shared utilities
│   ├── llama-impl.h                  [109]   # declarations for the above
│   ├── llama-ext.h                   [246]   # extra C++ API used by tools but not in include/llama.h
│   ├── llama-io.cpp                  [20]    # read/write interface base
│   ├── llama-io.h                    [40]    # llama_io_read_i / llama_io_write_i
│   ├── llama-mmap.cpp                [1,140] # mmap, mlock and direct-IO file loading     → §03
│   ├── llama-mmap.h                  [91]
│   └── llama-version.h.in            [4]     # generated version header
│
├── Architecture registry and model loading
│   ├── llama-arch.cpp                [1,726] # names and tensor names of every architecture → §04
│   ├── llama-arch.h                  [1,078] # enum llm_arch (192 values), enum llm_tensor, LLM_TN helpers
│   ├── llama-model.cpp               [4,008] # llama_model base, llama_model_mapping() switch       → §03
│   ├── llama-model.h                 [1,230] # llama_model, llama_layer, llama_hparams
│   ├── llama-model-loader.cpp        [2,084] # read GGUF metadata and tensors, split files, mmap     → §03
│   ├── llama-model-loader.h          [286]
│   ├── llama-model-saver.cpp        [622]    # write a model back to GGUF                            → §12
│   └── llama-model-saver.h          [39]
│
├── Context, parameters and batch
│   ├── llama-context.cpp             [5,663] # llama_context: decode, encode, graph build and compute → §08
│   ├── llama-context.h               [550]   # struct llama_context
│   ├── llama-cparams.cpp            [5]      # context parameter defaults
│   ├── llama-cparams.h              [81]     # llama_cparams
│   ├── llama-hparams.cpp            [381]    # model hyperparameter helpers
│   ├── llama-hparams.h              [620]    # llama_hparams (n_layer, n_head, n_embd, rope params, ...)
│   ├── llama-batch.cpp              [1,812]  # llama_batch_ext, ubatch split and allocation       → §08
│   └── llama-batch.h                [325]
│
├── Graph building
│   ├── llama-graph.cpp              [4,993]  # llm_graph_context: build_attn, build_ffn, build_norm → §04
│   └── llama-graph.h                [1,645]  # llm_graph_context, llm_graph_input_*, llm_graph_result
│
├── Memory and KV cache
│   ├── llama-memory.cpp             [153]    # llama_memory_i factory                            → §08
│   ├── llama-memory.h               [161]    # llama_memory_i, llama_memory_context_i
│   ├── llama-memory-hybrid.cpp      [286]    # KV cache plus recurrent state
│   ├── llama-memory-hybrid.h        [141]
│   ├── llama-memory-hybrid-idx.cpp   [1,077] # hybrid memory with indexed state
│   ├── llama-memory-hybrid-idx.h    [257]
│   ├── llama-memory-hybrid-iswa.cpp [287]    # hybrid memory with interleaved sliding-window attention
│   ├── llama-memory-hybrid-iswa.h   [141]
│   ├── llama-memory-recurrent.cpp   [1,550]  # recurrent state memory (Mamba, RWKV, recurrent layers)
│   ├── llama-memory-recurrent.h     [225]
│   ├── llama-kv-cache.cpp           [3,301]  # dense KV cache: cells, sequences, defrag           → §08
│   ├── llama-kv-cache.h             [511]    # llama_kv_cache, llama_kv_cache_context
│   ├── llama-kv-cache-iswa.cpp      [355]    # KV cache for interleaved sliding-window attention
│   ├── llama-kv-cache-iswa.h        [155]
│   ├── llama-kv-cache-dsa.cpp       [280]    # KV cache for DSA attention
│   ├── llama-kv-cache-dsa.h         [139]
│   ├── llama-kv-cache-dsa-iswa.cpp  [335]    # DSA plus sliding-window
│   ├── llama-kv-cache-dsa-iswa.h    [134]
│   ├── llama-kv-cache-msa.cpp       [395]    # KV cache for MSA attention
│   ├── llama-kv-cache-msa.h         [151]
│   ├── llama-kv-cache-dsv4.cpp      [2,473]  # KV cache for the DSV4 compressed state
│   ├── llama-kv-cache-dsv4.h        [443]
│   ├── llama-kv-cells.h            [735]     # llama_kv_cells: the cell table of a cache
│   ├── llama-moe-cache.cpp          [3,246]  # expert weights cache for MoE models
│   └── llama-moe-cache.h            [138]
│
├── Sampling and grammar
│   ├── llama-sampler.cpp            [4,381]  # all samplers: top-k, top-p, min-p, DRY, Mirostat, grammar → §09
│   ├── llama-sampler.h              [46]     # llama_sampler_chain
│   ├── llama-grammar.cpp            [1,864]  # GBNF parser and grammar state machine                 → §09
│   └── llama-grammar.h              [213]
│
├── Vocabulary and text
│   ├── llama-vocab.cpp              [5,193]  # SPM, BPE, WPM, UGM tokenizers, detokenization          → §10
│   ├── llama-vocab.h                [236]    # struct llama_vocab
│   ├── llama-vocab-regex.cpp        [857]    # regex helpers used by tokenizers
│   ├── llama-vocab-regex.h          [135]
│   ├── unicode.cpp                  [2,018]  # UTF-8 handling and unicode helpers                    → §10
│   ├── unicode.h                    [134]
│   ├── unicode-data.cpp             [12,228] # generated unicode tables (the largest file in src/)
│   └── unicode-data.h               [25]
│
├── Chat, adapters and quantization
│   ├── llama-chat.cpp               [957]    # built-in chat templates                                → §10
│   ├── llama-chat.h                 [75]
│   ├── llama-adapter.cpp            [531]    # LoRA adapters and control vectors                     → §14
│   ├── llama-adapter.h              [91]
│   ├── llama-quant.cpp              [4,084]  # quantization and imatrix logic                        → §12
│   └── llama-quant.h                [1]
│
└── models/                          [198 files, 57,807 lines]  # one file per architecture   → §04
```

### src/models/: 198 architecture files

The naming rule is simple: the file is the lowercase GGUF architecture name, the same string
that `LLM_ARCH_NAMES` in `src/llama-arch.cpp` returns, plus `.cpp`. For example
`LLM_ARCH_QWEN4EXP` is `"qwen4exp"`, so the file is `src/models/qwen4exp.cpp`.

`src/models/models.h` declares one class per architecture, for example `llama_model_afmoe`.
Each file implements the methods of that class: `load_arch_hparams`, `load_arch_tensors`
and `build_arch_graph`. `llama_model_mapping()` in `src/llama-model.cpp` is one big
`switch (arch)` that returns `new llama_model_<arch>(params)` for each enum value.

The enum `llm_arch` in `src/llama-arch.h` has 192 values but the folder has 198 files. Some
architectures have more than one file (base, MoE, vision or embedding variants), and
`models.h` shares base classes between them.

Sample names: `llama.cpp`, `qwen4exp.cpp` (1,870 lines, the largest), `deepseek4.cpp`
(1,520), `deepseek41.cpp` (1,247), `hy-v4-flash.cpp` (1,133), `glm5-next.cpp` (1,120),
`dspark.cpp` (1,058), `qwen3next.cpp` (808), `clip.cpp` (18), `mistral4.cpp` (6).

## ggml: the tensor library

`ggml/` is a separate CMake project inside the repo. `ggml/src/ggml.c` is the generic core:
tensor creation, metadata and operation dispatch. `ggml/src/ggml-backend.cpp` and
`ggml-alloc.c` handle devices, buffers and graph allocation. Backend folders implement the
same operations for one hardware family.

```text
ggml/                                                     [1,187 files, 558,403 lines]
├── include/                            [23 files, 4,772 lines]     # public headers         → §05
│   ├── ggml.h                          [2,935]   # core types, ops, ggml_* functions
│   ├── ggml-backend.h                  [496]     # backends, buffers, schedulers
│   ├── ggml-alloc.h                    [95]      # graph allocator
│   ├── ggml-cpu.h                      [152]     # CPU backend extras (repack, threadpool)
│   ├── ggml-opt.h                      [256]     # optimizer API
│   ├── gguf.h                          [212]     # GGUF reader/writer                         → §02
│   ├── ggml-cuda.h, ggml-metal.h, ggml-vulkan.h, ggml-sycl.h, ggml-opencl.h, ...   # one per backend
│   └── ggml-cpp.h                      # C++ RAII helpers
│
├── src/                                [1,164 files, 553,631 lines]  # the rest of ggml
│   ├── ggml.c                          [8,470]   # core tensor and op code                   → §05
│   ├── ggml-common.h                   [1,947]   # shared block and quantization definitions
│   ├── ggml-quants.c                   [5,875]   # quantize and dequantize for every type     → §12
│   ├── ggml-quants.h                   [121]
│   ├── ggml-alloc.c                    [1,266]   # graph allocator                           → §05
│   ├── ggml-backend.cpp                [3,245]   # backend registry, buffers, scheduler       → §05
│   ├── ggml-backend-reg.cpp            [607]     # load all backends at runtime
│   ├── ggml-backend-meta.cpp           [2,767]   # meta backend: one tensor split over devices
│   ├── ggml-backend-dl.cpp             [48]      # dynamic loading of backend libraries
│   ├── ggml-backend-impl.h            [310]
│   ├── ggml-opt.cpp                    [1,094]   # optimizers (SGD, Adam) on ggml graphs
│   ├── ggml-threading.cpp / .h         [12]      # thread helpers
│   ├── ggml.cpp                       [26]      # terminate handler that prints a backtrace
│   ├── ggml-impl.h                    [903]     # internal macros and helpers
│   ├── ggml-feats.h                   [177]     # CPU feature flags
│   └── gguf.cpp                       [1,752]   # GGUF reader/writer                        → §02
│
├── src/ggml-cpu/                       [69 files, 99,676 lines]     # CPU backend             → §06
│   ├── ggml-cpu.c                     [4,146]   # CPU backend: device, buffers, compute
│   ├── ggml-cpu.cpp                   # backend registration
│   ├── ops.cpp                       [13,028]  # CPU implementations of most ops
│   ├── binary-ops.cpp, unary-ops.cpp, vec.cpp, traits.cpp, repack.cpp, quants.c, hbm.cpp
│   ├── arch/                          [16 files, 38,929 lines]  # SIMD kernels per ISA (x86 AVX, ARM NEON, ...)
│   ├── spacemit/                      [15 files, 16,273 lines]  # RISC-V SpacemiT kernels
│   ├── llamafile/                     [2 files, 4,912 lines]    # tinyBLAS GEMM
│   ├── amx/                           [5 files, 2,898 lines]    # Intel AMX kernels
│   ├── kleidiai/                      [4 files, 3,286 lines]    # ARM KleidiAI kernels
│   └── tiled/                         [4 files, 2,178 lines]    # tiled matmul
│
├── src/ggml-cuda/                     [346 files, 62,161 lines]    # NVIDIA CUDA             → §07
│   ├── ggml-cuda.cu                   [4,388]   # device, buffers, op dispatch
│   ├── mmq.cu, mmvq.cu, fattn-*.cu    # quantized matmul and flash attention
│   ├── template-instances/           [154 files] # generated instantiations (mmq*, mmf*, fattn*)
│   ├── common.cuh, common-*.cuh      # shared device code
│   └── vendors/                      # vendor-specific headers
│
├── src/ggml-hip/                     [0 files]                    # HIP (AMD): no sources of its own → §07
│                                     #   its CMakeLists compiles ../ggml-cuda/*.cu with hipcc
├── src/ggml-musa/                    [2 files, 124 lines]         # Moore Threads: mudnn.cu
├── src/ggml-metal/                   [18 files, 21,404 lines]     # Apple Metal             → §07
│   ├── ggml-metal.cpp, ggml-metal-device.m, ggml-metal-ops.cpp, ggml-metal-fusion.cpp
│   └── kernels/                      [41 .metal files]
├── src/ggml-vulkan/                  [12 files, 31,406 lines]     # Vulkan                  → §07
│   ├── ggml-vulkan.cpp               # the whole backend driver
│   ├── ggml-vulkan-codegen.cpp, ggml-vulkan-shaderc.cpp, ggml-vulkan-comm.cpp
│   └── vulkan-shaders/               [175 .comp, 40 .glsl shaders]
├── src/ggml-sycl/                    [188 files, 60,657 lines]    # Intel SYCL              → §07
├── src/ggml-opencl/                  [75 files, 49,889 lines]     # OpenCL                  → §07
│   ├── ggml-opencl.cpp, cl-common.cpp, cl-program-cache.cpp
│   └── kernels/                      [312 .cl kernel files]
├── src/ggml-cann/                    [6 files, 9,965 lines]       # Huawei Ascend CANN
├── src/ggml-webgpu/                  [4 files, 10,717 lines]      # WebGPU
├── src/ggml-openvino/                [123 files, 31,474 lines]    # Intel OpenVINO
├── src/ggml-hexagon/                 [157 files, 107,405 lines]   # Qualcomm Hexagon NPU
├── src/ggml-rpc/                     [7 files, 5,132 lines]       # RPC backend (remote ggml over network)
├── src/ggml-virtgpu/                 [39 files, 4,754 lines]      # virtual GPU backend
├── src/ggml-et/                     [67 files, 23,074 lines]      # ET accelerator backend
├── src/ggml-zdnn/                   [14 files, 2,285 lines]       # IBM zDNN
├── src/ggml-zendnn/                 [1 file, 938 lines]           # AMD ZenDNN
├── src/ggml-hrx/                    [17 files, 3,350 lines]       # HRX accelerator
└── src/ggml-blas/                   [1 file, 541 lines]           # BLAS backend
```

The GPU folders are the largest part of the repo. `ggml-hexagon` alone is 107,405 lines, more
than `src/`. Most of it is generated or DSP-specific code, not hand-written C++.

## common/ and tools/

`common/` is a static helper library that every tool links. It holds argument parsing, the
chat template engine, the sampling helpers and the speculative decoding loop. `tools/`
holds the actual programs.

```text
common/                                                   [101 files, 49,714 lines]
├── arg.cpp / arg.h                   [4,981]  # the shared llama_* CLI argument parser      → §01
├── common.cpp / common.h             [2,994 / 1,442] # params struct, init, batch helpers
├── chat.cpp / chat.h                 [2,245 / 554] # chat message handling and templates        → §10
├── chat-auto-parser.cpp / .h         # detect the template family and pick a parser
├── chat-auto-parser-helpers.cpp / .h
├── chat-peg-parser.cpp / .h          # PEG parser for chat output
├── chat-diff-analyzer.cpp            [1,652]  # compare template outputs
├── chat-tts-norm.cpp / .h            [902]    # text normalization for TTS output
├── jinja/                            [13 files, 7,242 lines] # Jinja engine for chat templates → §10
│   ├── lexer.cpp, parser.cpp, runtime.cpp, value.cpp, string.cpp, caps.cpp
│   └── README.md
├── parsers/                          [25 files, 3,999 lines] # tool-call parsers per model family → §10
│   ├── parsers.cpp / parsers.h
│   └── qwen3-coder.cpp, deepseek.cpp, gpt-oss.cpp, harmony-xml.cpp, kimi-k2.cpp, ...
├── sampling.cpp / sampling.h         [1,099]  # sampler chains for the tools                → §09
├── speculative.cpp / speculative.h   [3,817]  # draft-model and ngram speculative decoding  → §09
├── ngram-cache.cpp, ngram-map.cpp, ngram-mod.cpp  # ngram helpers for speculative decoding
├── json-schema-to-grammar.cpp / .h    [1,100]  # JSON schema to GBNF                        → §09
├── json.cpp / json.h, json-schema.cpp / .h, peg-parser.cpp / .h [2,262]
├── grammar-related: llguidance.cpp             # optional LLGuidance integration
├── fit.cpp / fit.h                   [1,245]  # memory fitting for -ngl / tensor placement
├── download.cpp / download.h         [1,257]  # HTTP(S) download for -hf and -mu
├── hf-cache.cpp / hf-cache.h                   # Hugging Face cache lookup
├── http.h, preset.cpp / .h, subproc.cpp / .h, file-lock.cpp / .h
├── imatrix-loader.cpp / .h                     # read importance matrices                  → §12
├── reasoning-budget.cpp / .h                   # cap reasoning tokens
├── trie.cpp / .h                              # trie for grammar candidates
├── console.cpp / .h                  [1,165]  # terminal input and state
├── debug.cpp / .h, log.cpp / .h       [566]    # logging
├── unicode.cpp / .h                           # UTF-8 helpers
└── base64.hpp, win-app.manifest
```

```text
tools/                                                    [229 files, 122,779 lines]
├── server/                           [85 files, 52,500 lines]  # llama-server, the HTTP API → §11
│   ├── server.cpp, main.cpp          # entry point and HTTP routes
│   ├── server-context.cpp            # one or more model instances behind the server
│   ├── server-http.cpp, server-queue.cpp, server-slot-sched.cpp, server-models-sched.cpp
│   ├── server-chat.cpp               # chat completion and template handling
│   ├── server-task.cpp              # one request from JSON to response
│   ├── server-models.cpp            # model download and management
│   ├── server-stream.cpp, server-realtime.cpp, server-schema.cpp, server-decision.cpp
│   ├── server-tools.cpp, server-mcp.cpp, server-common.cpp, server-service.cpp
│   └── tests/                        # server unit tests and fixtures
├── cli/                              [8 files, 1,334 lines]    # llama-cli, the interactive chat  → §01
├── completion/                       [2 files, 960 lines]      # llama-completion, raw completion
├── mtmd/                             [109 files, 55,316 lines] # multimodal: image, audio, video    → §14
│   ├── mtmd.cpp, mtmd-image.cpp, mtmd-audio.cpp, mtmd-graph.cpp, mtmd-model.cpp
│   ├── mtmd-helper*.cpp, mtmd-cli.cpp, mtmd-subcontext.cpp
│   └── models/, legacy-models/, tests/
├── llama-bench/                      [2 files, 2,539 lines]    # llama-bench speed benchmark      → §01
├── batched-bench/                    [2 files, 256 lines]      # batch size sweep
├── perplexity/                       [2 files, 2,084 lines]    # llama-perplexity
├── quantize/                         [2 files, 1,066 lines]    # llama-quantize                    → §12
├── imatrix/                          [1 file, 2,679 lines]     # importance matrix                 → §12
├── gguf-split/                       [1 file, 636 lines]       # split and merge GGUF files        → §02
├── results/                          [1 file, 180 lines]       # compare two result files
├── export-lora/                      [1 file, 443 lines]       # export a LoRA adapter             → §14
├── cvector-generator/                [3 files, 879 lines]      # control vector generator          → §14
├── tuning/                           [5 files, 1,089 lines]    # flash attention tuning            → §14
├── fit-params/                       [2 files, 82 lines]       # suggest offload parameters
├── tokenize/                         [1 file, 222 lines]       # llama-tokenize                    → §10
├── tts/                              [1 file, 262 lines]       # text to speech
├── rpc/                              [1 file, 252 lines]       # rpc-server for the RPC backend    → §07
└── connect/                          [0 files]                 # CMake only: downloads llama-connect
                                                               #   from a separate repository
```

## The rest: conversion, gguf-py, tests, examples, docs, scripts

```text
conversion/                           [142 files, 35,733 lines]   # Python model converters → §13
├── base.py, base_hf.py, gguf_writer.py, tensor_mapping.py, ...  # shared base classes
└── <model>.py                         # one or more files per model family: llama.py, qwen.py, ...

gguf-py/                              [25 files, 22,074 lines]    # the GGUF Python package  → §02
├── gguf/                              # reader, writer, constants, vocab, quants
├── examples/, tests/

tests/                                [102 files, 92,075 lines]
├── test-backend-ops/                   # per-op correctness tests for every backend
│   ├── main.cpp, common.cpp, attention.cpp, conv.cpp, gemm.cpp, fusion.cpp, recurrent.cpp
├── llama-context/                     # context tests: KV cache, recurrent state, runner
├── peg-parser/, pre-tokenizer/, fusion/, snapshots/
├── test-chat.cpp                     [10,173]  # the largest test file
├── test-mtmd-model.cpp               [5,169]
├── test-jinja.cpp                    [4,458]
├── test-model-resolution.cpp         [2,964]
├── test-chat-auto-parser.cpp         [2,728]
├── test-llama-archs.cpp              [2,406]
├── test-backend-sampler.cpp          [2,243]
├── test-grammar-integration.cpp, test-gguf.cpp, test-kv-cache.cpp, test-rope.cpp,
│   test-sampling.cpp, test-quantize-fns.cpp, test-tokenizer-0.cpp, test-c.c, ...
└── test_conversion_fp8.py, test_kv_cache_scales.py, *.sh helper scripts

examples/                             [49 files, 16,499 lines]
├── simple/, simple-chat/, simple-cmake-pkg/, batched/, batched.swift, embedding/, parallel/
├── speculative/, speculative-simple/, lookahead/, lookup/, passkey/, retrieval/
├── gguf/, gguf-hash/, eval-callback/, training/, diffusion/, idle/, debug/, gen-docs/
├── llama.android/, llama.swiftui/, sycl/, model-conversion/, convert-llama2c-to-ggml/
├── llama-eval/, test-cmake/, convert_legacy_llama.py
└── deprecation-warning/              # shows the new call for a deprecated API

docs/                                 [56 .md files]          # build, install, models, multimodal,
                                                              #   speculative, moe-cache, release, ops/
scripts/                              [35 files, 16,344 lines] # build-info.sh, hf.sh,
                                                              #   server-bench.py, compare-llama-bench.py,
                                                              #   gen-unicode-data.py, get-wikitext-2.sh,
                                                              #   moe-cache-tune.py, release.sh, apple/, hip/, jinja/
models/                               [87 .jinja, 19 .gguf]    # chat templates and tiny test models
grammars/                             [8 .gbnf]               # example grammars
vendor/                               [20 files, 214,138 lines]
├── nlohmann/json.hpp                 # JSON for C++
├── cpp-httplib/httplib.h             # HTTP server and client
├── miniaudio/miniaudio.h             # audio decoding
├── sheredom/subprocess.h             # spawn child processes
├── hash/                            # sha1, sha256, xxhash
└── wuffs/                           # image decoders (PNG, JPEG, ...)
app/                                  [3 files, 806 lines]     # `llama` unified binary
├── llama.cpp                        # dispatches to serve, cli, server, bench, quantize, ...
├── service.cpp                      # background service mode
└── download.cpp                     # model download subcommand
pocs/                                 [2 files, 484 lines]     # vdot: dot-product experiments
benches/                              [7 files]               # notes and logs for DGX Spark, M2 Ultra, Nemotron
ci/                                   [3 files]               # CI notes
ui/                                   [859 .ts, 659 .svelte]   # chat web app for llama-server
```

## Where to start reading

1. `include/llama.h` (1,787 lines). Read the opaque types and the `llama_model_*`,
   `llama_context_*` and `llama_sampler_*` function groups. This is the whole public contract.
   Next: §01.
2. `src/llama.cpp` (614 lines). It defines the C functions from step 1 and forwards them to
   the C++ objects. Next: §03.
3. `src/llama-model-loader.cpp` and `src/llama-model.cpp`. Follow how a GGUF file becomes a
   `llama_model`, and how `llama_model_mapping()` picks a class from `src/models/`. Next: §03.
4. `src/llama-context.cpp` (5,663 lines). Read `llama_context::decode` (line 2,472) and
   `llama_context::graph_compute` (line 3,485). Next: §08.
5. `src/llama-graph.cpp` and `src/llama-graph.h`. Read `llm_graph_context` and one `build_*`
   function, then `src/models/llama.cpp` for the same step in one architecture. Next: §04.
6. `ggml/include/ggml.h`, then `ggml/src/ggml.c` (8,470 lines). Read tensor creation,
   `ggml_build_forward`, and one op such as `ggml_mul_mat`. Next: §05.
7. `ggml/src/ggml-cpu/ggml-cpu.c` and `ggml/src/ggml-cpu/ops.cpp`. This is the reference CPU
   implementation every backend copies. Next: §06.
8. One GPU backend, `ggml/src/ggml-cuda/ggml-cuda.cu` (4,388 lines) or the smaller
   `ggml/src/ggml-metal/`, then `ggml/src/ggml-backend.cpp` to see how the scheduler picks it.
   Next: §07.
9. Finally `tools/server/server.cpp` and `common/arg.cpp` to see how a user reaches all of
   this through HTTP or the command line. Next: §11.

## Not confirmed

- The exact purpose of a few small folders is not written in their code: `benches/` and `ci/`
  hold only notes and logs, and `skills/` holds agent instructions, not build inputs.
- The count of model files (198) against architecture enum values (192) is measured, but I did
  not check which six architectures have more than one file.
- Line counts depend on what is counted as a source file. The `ui/` folder has about 1,518
  `.ts` and `.svelte` files that the `.c .cpp .h ...` filter does not count.
- Some GPU backend folders mix generated code with hand-written code. I did not separate them.
