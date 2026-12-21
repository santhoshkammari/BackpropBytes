# 15. Source tree

> Scope: where everything lives in the SGLang repository at commit 326c444, how the tree is organized, and where each part of this guide comes from. Counts are Python files and lines at that commit.

## In one picture

```mermaid
flowchart TD
  R["SGLang repository: about 3.7M lines of Python"] --> P["python/: the sglang package and setup"]
  R --> RS["rust/: Rust extension crates"]
  R --> RT["sgl-router/: standalone router and KV indexer"]
  R --> T["test/: about 1.08M lines of tests"]
  R --> D["docs/: Mintlify documentation"]
  R --> B["benchmark/, examples/, scripts/"]
  R --> PR["proto/: gRPC definitions"]
  R --> DK["docker/, 3rdparty/"]
  P --> SRT["sglang/srt: the serving runtime, about 1.25M lines in 2,818 files"]
  P --> API["sglang/api: client-side API"]
  P --> CLI["sglang/cli, launch_server.py"]
  P --> LANG["sglang/lang: frontend language"]
  P --> KER["sglang/kernels, compile_deep_gemm.py"]
  P --> MMG["sglang/multimodal_gen"]
```

The repository is a Python package plus a Rust workspace plus tests and docs. Almost all of the serving logic is inside one package, `python/sglang/srt`, and inside it the code is organized by layer: the entrypoints and managers that move requests, the scheduler and memory code that decides, the model executor and layers that compute, and the backends that talk to hardware.

## What this part does

- **In:** a feature to find, a stack trace to follow, or a claim in another section to check.
- **Out:** the path where that code lives, which of the 14 preceding sections covers it, and the size of each area so you know what you are walking into.
- **Why it exists:** a 3.7M-line repository is only navigable if you know the shape. This section is the map: it records the clusters, what each one owns, and the reading path from an HTTP request down to a CUDA kernel.

## File map

### Repository top level

| Path | What it holds |
| - | - |
| `python/` | The `sglang` package, `setup.py`, and per-platform `pyproject*.toml` (`pyproject.toml`, `_cpu`, `_npu`, `_xpu`, `_other`). |
| `rust/` | Rust crates: `sglang-server`, `sglang-radix-tree`, `sglang-mm`, `sglang-processor`, `sglang-api-types`, `sglang-api-codegen`, `sglang-bench`. Built as extensions the Python code calls. |
| `sgl-router/` | A separate Rust router crate: request routing, load balancing, and `sgl-kv-indexer` (KV-aware routing), with its own `ARCHITECTURE.md`, `REFERENCE.md`, benches and tests. |
| `proto/` | gRPC definitions (`proto/sglang/...`) used by the gRPC server path. |
| `test/` | The test suite, about 4,066 files and 1.08M lines: unit, integration, model, distributed, hardware and nightly tests. |
| `docs/` | Mintlify documentation: `docs/docs/` (get-started, basic-usage, advanced-features, hardware-platforms, references, developer-guide, supported-models, sglang-diffusion) plus `cookbook/`, `cards/`, demos and generated snippets. |
| `benchmark/`, `examples/`, `scripts/`, `tools/` | Benchmark harnesses, example programs, release and CI scripts, developer tools. |
| `docker/`, `3rdparty/`, `assets/` | Container files, vendored third-party code, images. |

### Inside `python/sglang`

| Path | What it holds |
| - | - |
| `srt/` | The serving runtime: everything this guide covers. |
| `api/` | The client-facing API surface. |
| `cli/`, `launch_server.py` | Command-line entry and the `sglang.launch_server` module. |
| `lang/` | The frontend language for structured generation. |
| `kernels/`, `compile_deep_gemm.py` | Kernel packages and the DeepGEMM compile helper. |
| `multimodal_gen/` | Multimodal generation (outside the serving runtime). |
| `encoder/` | Encoder-side helpers. |
| `utils.py`, `version.py`, `check_env.py`, `_lazy_import.py`, `_platform_stubs.py`, `profiler.py` | Shared utilities and lazy-import scaffolding. |

### Inside `python/sglang/srt`, by size

Python files and lines at this commit; the right column is the section of this guide that covers it.

| Directory | Files | Lines | What it owns | Section |
| - | - | - | - | - |
| `layers/` | 545 | 280,200 | Every model layer: attention, MLP, MoE, norms, quantized linears, rotary, linear-attention variants, fused kernels. | §06, §07 |
| `models/` | 374 | 230,819 | One module per model family, plus model registry and config glue. | §07 |
| `mem_cache/` | 243 | 133,945 | KV pools, page allocators, radix cache, HiCache, mamba state, storage backends. | §04 |
| `hardware_backend/` | 176 | 61,246 | Per-vendor kernels and runtime shims (NVIDIA, AMD, NPU, XPU, MPS, MLU, ...). | §06 |
| `managers/` | 90 | 61,221 | The processes: `scheduler.py`, `tokenizer_manager.py`, `detokenizer_manager.py`, `data_parallel_controller.py`, `req.py`, `io_struct.py`, overlap utilities. | §02, §03 |
| `disaggregation/` | 72 | 46,646 | PD/EPD disaggregation: transfer backends (NIXL, Mooncake, Ascend), bootstrap, KV managers. | §10 |
| `speculative/` | 85 | 44,720 | EAGLE, draft models, MTP, n-gram, draft workers, verification. | §09 |
| `entrypoints/` | 92 | 42,394 | `engine.py`, `http_server.py`, the OpenAI-compatible server, Anthropic/Cohere/Ollama adapters, gRPC. | §01 |
| `multimodal/` | 147 | 41,828 | Media loading, per-family processors, M-RoPE, ViT graphs, transport. | §12 |
| `model_executor/` | 75 | 33,154 | Model runner, CUDA graph runners, forward batch, capture, piecewise graphs. | §05 |
| `arg_groups/` | 103 | 31,006 | Config field namespaces, resolution hooks, `pipeline.py`, CLI generation. | §14 |
| `configs/` | 111 | 25,533 | Model configs, device configs, load config. | §07, §14 |
| `lora/` | 72 | 25,163 | Adapter loading, layer wrappers, memory pool, drainer, MoE LoRA. | §12 |
| `function_call/` | 57 | 21,208 | Tool-call detectors and the parser. | §13 |
| `distributed/` | 42 | 17,363 | Process groups, communication ops, parallel state. | §11 |
| `utils/` | 63 | 16,860 | Shared helpers: network, memory, logging, tensors, import guards. | all |
| `model_loader/` | 24 | 13,491 | Weight loading formats and loaders. | §07 |
| `parser/` | 24 | 12,291 | Reasoning parsers, template manager, harmony, answer frames. | §13 |
| `debug_utils/` | 92 | 11,696 | Dump, replay and debugging helpers. | §14 |
| `rocm_muse_spark/` | 22 | 10,447 | AMD-specific runtime pieces. | §06 |
| `observability/` | 20 | 9,892 | Metrics, timing, tracing, logging, dumps, profilers. | §14 |
| `weight_cache/` | 24 | 8,764 | Weight caching and loading acceleration. | §07 |
| `sampling/` | 31 | 7,387 | Samplers, penalties, logit processors, verifiers. | §08 |
| `kv_canary/` | 57 | 5,154 | KV correctness checks. | §04 |
| `hf_transformers/` | 9 | 4,942 | Vendored/adapted HF pieces. | §07 |
| `kernel_plugins/` | 16 | 4,941 | Pluggable vendor kernels. | §06 |
| `eplb/` | 14 | 4,825 | Expert-parallel load balancing. | §11 |
| `beam_search/` | 19 | 4,215 | Beam search state and scoring. | §08 |
| `rust_server/` | 6 | 4,048 | Python side of the Rust server path. | §01 |
| `constrained/` | 10 | 3,706 | Grammar backends (XGrammar, outlines, llguidance) and masks. | §08 |
| `dllm/` | 12 | 3,575 | Diffusion language models. | §07 |
| `elastic_ep/` | 9 | 2,630 | Elastic expert parallelism. | §11 |
| `compilation/` | 12 | 2,087 | `torch.compile` integration and pieces. | §05 |
| `batch_overlap/` | 4 | 2,040 | Overlapping batch preparation with execution. | §03 |
| `platforms/` | 12 | 1,692 | Platform detection and capability tables. | §14 |
| `batch_invariant_ops/` | 3 | 1,599 | Bit-exact batched operations. | §05 |
| `live_update/` | 11 | 1,277 | Updating weights and config without a restart. | §07 |
| `session/` | 3 | 1,138 | Streaming sessions that hold KV across requests. | §04 |
| `server_args.py` | 1 | 1,089 | `ServerArgs`, `resolve_once`, `PortArgs`. | §14 |
| `runtime_context.py` | 1 | 2,362 | Published config bags, `ParallelContext`, flags, resources, overrides. | §14 |
| `environ.py` | 1 | 3,326 | The `SGLANG_*` environment variables. | §14 |
| `constants.py`, `plugins/`, `autotune_configs/`, `monokernels/`, `connector/`, `state_capturer/`, `weight_sync/` | small | small | Constants, plugin loading, autotune tables, fused monokernels, connectors, state capture, weight sync. | various |

## How it works, step by step

### 1. Three languages, one product

The repository is mostly Python, but two Rust areas matter. `rust/` builds extension crates that the Python runtime imports: a radix tree, multimodal helpers, a processor, API types, and a server crate. `sgl-router/` is a separate product: a router that fronts many SGLang servers, with its own KV-aware indexer crate. Reading the serving runtime does not require reading the Rust, but a stack trace that ends in a Rust frame usually points there.

### 2. The package is flat, the runtime is layered

`python/sglang/srt` has no deep nesting by design: a request lives in `managers/`, is scheduled there, uses `mem_cache/`, runs through `model_executor/`, computes in `layers/` and `models/`, and is served from `entrypoints/`. Cross-cutting concerns (`utils/`, `observability/`, `configs/`, `arg_groups/`) sit beside them rather than above them. When you look for something, start from the process you are in, not from an abstract architecture layer.

### 3. The reading path of this guide

The 14 sections before this one follow the life of a request and the parts that change it:

1. §01 entrypoints → §02 tokenizer manager and IO
2. §03 scheduler → §04 KV cache and RadixAttention
3. §05 model runner and CUDA graphs → §06 attention backends
4. §07 models and loading → §08 sampling and constrained decoding
5. §09 speculative decoding → §10 PD disaggregation
6. §11 parallelism and EPLB → §12 multimodal and LoRA
7. §13 structured output and parsers → §14 observability and configuration

A concrete way to use it: take a request id from a log line, find the stage timings (§14 lists the stages), then open the file for that stage in `managers/` or `disaggregation/`, and follow the call into `mem_cache/` or `model_executor/` from there.

### 4. Where the size is

Three directories hold most of the code: `layers/` (280k lines), `models/` (231k) and `mem_cache/` (134k). That is the nature of an inference engine: many model families, many quantized layer variants, and a memory layer with several pools and storage tiers. The control plane is comparatively small: `managers/` is 61k lines for all six processes, `arg_groups/` 31k, `observability/` 10k. When a claim about behaviour is disputed, the control-plane file is usually short enough to read whole.

### 5. Platform code is behind interfaces

Hardware support is split between `platforms/` (detection and capability tables), `hardware_backend/` (vendor kernels and shims), `kernel_plugins/` (pluggable kernels) and the `*_hooks` in `arg_groups/` that adjust defaults per platform. The rest of the runtime asks for capabilities through `get_platform()` and picks backends through the resolved config, so a new vendor is added mostly in those directories rather than by editing the scheduler.

### 6. Tests mirror the tree

`test/` is organized by concern rather than by directory: `test/srt/` for runtime behaviour, model tests, distributed and multi-node tests, hardware-specific suites, and per-feature files. Because the suite is over a million lines, the useful habit is to search it for the exact flag or class you are changing (`grep -rn "log_requests_level" test/`) rather than to run it whole; `docs/docs/developer_guide/` explains the supported test commands.

### 7. Documentation is part of the tree

`docs/docs/` is the user and developer manual: `get-started/install.mdx` for installation, `basic_usage/cli_guide.mdx` for flags, `references/environment_variables.mdx` for the environment surface, `advanced_features/` for features such as attention backends, CUDA graphs and speculative decoding, `hardware-platforms/` for vendor notes, and `developer_guide/` for contribution and testing. When this guide and the docs disagree, the source at the pinned commit wins, but the docs explain intent.

### 8. Installing from source

The package is installed from `python/` (`pip install -e "python"` for development, with extra index URLs for the pinned kernel wheels; `pip install --prerelease=allow sglang` for a release). The per-platform `pyproject_*.toml` files select the dependencies for CPU, NPU, XPU or other targets. The entry point is `sglang.launch_server` (`python/sglang/launch_server.py`), which constructs `ServerArgs` and calls into `srt/entrypoints/http_server.py`.

## Key data structures

Not a runtime structure section: the "data structures" here are the tree's organizing units.

| Unit | Where | Meaning |
| - | - | - |
| Package | `python/sglang` | One installable distribution; `srt` is the serving runtime inside it. |
| Namespace | `srt/arg_groups/fields/*.py` | A group of configuration fields (`serving`, `parallel`, `memory`, `schedule`, `spec`, `disagg`, `lora`, `mm`, `model`, `observability`, `exec_`, `device`). |
| Process | `srt/managers/*.py` | One OS process role: HTTP/tokenizer, detokenizer, scheduler, DP controller, and the model worker ranks. |
| Layer stack | `srt/layers`, `srt/models` | Reusable layer implementations; per-family model classes that assemble them. |
| Memory tier | `srt/mem_cache` | Device KV pool, host cache, storage backend, radix tree over them. |
| Backend | `srt/hardware_backend`, `srt/platforms` | Vendor implementation chosen by capability. |
| Rust crate | `rust/`, `sgl-router/` | Compiled extension or separate router binary. |

## Pseudocode

A navigation recipe, not executable code:

```text
find_feature(flag_or_class):
    path = grep -rn flag_or_class python/sglang/srt
    if in arg_groups/fields:        read the namespace, then its hook in arg_groups/
    elif in managers/:             it runs in a process; check entrypoints/ for who starts it
    elif in mem_cache/:            it is a memory decision; check §04
    elif in model_executor/:       it is a forward/launch decision; check §05
    elif in layers/ or models/:    it is compute; check §06 or §07
    elif in speculative/ or disagg/: check §09 or §10
    then grep -rn flag_or_class test/ for the behaviour the tests pin
```

## Knobs

The tree itself is selected by:

| Knob | Where | Effect |
| - | - | - |
| `python/pyproject*.toml` | packaging | Which platform's dependencies are installed. |
| `pip install -e "python[all]"` and extras | packaging | Which optional features (kernels, backends, docs) are present. |
| Environment variables `SGLANG_*` | `srt/environ.py` | Behaviour switches documented in `docs/docs/references/environment_variables.mdx`. |
| `--config` | `prepare_server_args` | Load a whole configuration from JSON. |

## How it connects

- **← From §01–§14:** every section cites paths in this tree; this section is the index that ties them together.
- **→ To the rest of the repository:** tests (`test/`), docs (`docs/`), the Rust crates and the router are outside this guide's scope, but they are where you verify and extend what the 14 sections describe.

## Not confirmed

- File and line counts are exact counts at commit 326c444 for Python files only; they will drift as the upstream tree changes.
- The "Section" column maps each directory to the section that covers it most, but most directories are touched by several sections (for example `utils/` is used everywhere).
- The router (`sgl-router/`) and the Rust crates are outside the scope of this guide; their descriptions come from their readmes and directory names, not from a full read.
- Installation commands come from the repository README at this commit and may change with the packaging files.
