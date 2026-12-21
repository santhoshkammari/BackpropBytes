# 11. torch.compile, CUDA graphs, platforms and custom ops

> Scope: `vllm/compilation/`, `vllm/config/compilation.py`, the optimization levels in `vllm/config/vllm.py`, `vllm/ir/`, `vllm/kernels/`, `vllm/triton_utils/`, `vllm/cute_utils/`, `vllm/tilelang_utils/`, `vllm/platforms/`, platform plugins in `vllm/plugins/`, `vllm/model_executor/custom_op.py`, `vllm/_custom_ops.py`, `vllm/forward_context.py`, the CUDA graph manager of model runner V2 in `vllm/v1/worker/gpu/`, and the native build (`setup.py`, `CMakeLists.txt`, `cmake/`, `csrc/`). Source: vLLM commit ee7be14.

## In one picture

```mermaid
flowchart TD
    accTitle: In one picture
    accDescr: Flowchart: Model class with @support_torch_compile; TorchCompileWithNoGuardsWrapper; Dynamo trace once, batch dim dynamic; VllmBackend; Compile cache lookup; split_graph at ...
    A["Model class with @support_torch_compile"] --> B["TorchCompileWithNoGuardsWrapper"]
    B --> C["Dynamo trace once, batch dim dynamic"]
    C --> D["VllmBackend"]
    D --> E["Compile cache lookup"]
    D --> F["split_graph at attention ops"]
    F --> G["Piecewise submodules"]
    F --> H["Splitting ops such as unified_attention_with_output"]
    G --> I["PiecewiseBackend per submodule"]
    I --> J["Inductor compile per compile range"]
    J --> K["PostGradPassManager fusion passes"]
    I --> L["CUDAGraphWrapper PIECEWISE"]
    H --> M["Run eager, outside graphs"]
    N["CudaGraphManager in model runner V2"] --> O["FULL graph of whole model"]
    N --> P["Dispatch to PIECEWISE or NONE"]
    P --> L
    Q["current_platform"] --> D
    Q --> L
    Q --> R["CustomOp dispatch forward_cuda or forward_native"]
    R --> S["torch.ops._C kernels from csrc"]
```

## What this part does

This part makes the model forward pass fast. It does that in four ways.

1. **Compilation.** vLLM uses `torch.compile`. Dynamo is the PyTorch part that reads Python bytecode and records a graph. Inductor is the PyTorch compiler that turns that graph into Triton or C++ kernels. vLLM traces the model one time. It marks the batch (token) dimension as dynamic. Then it splits the graph at attention. It compiles each piece with Inductor for a set of size ranges.
2. **CUDA graphs.** A CUDA graph is a recorded list of GPU kernel launches. Replay of the graph launches all kernels with one CPU call. This removes CPU launch overhead. vLLM records graphs for fixed batch sizes. It pads each real batch up to the next recorded size.
3. **Platforms.** A *platform* is a Python class that describes one kind of hardware (CUDA, ROCm, XPU, CPU, TPU or an out-of-tree device). vLLM finds the platform once at import time. The object is `vllm.platforms.current_platform`. Much of the code asks this object what to do.
4. **Custom ops.** A *custom op* is a layer with several implementations. `CustomOp` picks `forward_cuda`, `forward_hip`, `forward_cpu` and so on from the platform. Native kernels are written in C++ and CUDA in `csrc/`. They are exposed as `torch.ops._C.*` and wrapped in `vllm/_custom_ops.py`.

The default is optimization level O2. O2 uses mode `VLLM_COMPILE` and `cudagraph_mode=FULL_AND_PIECEWISE` (see `vllm/config/vllm.py`, `OPTIMIZATION_LEVEL_02`).

## File map

### vllm/compilation/

| File | Role |
|---|---|
| `__init__.py` | Package marker. |
| `decorators.py` | `support_torch_compile`, `ignore_torch_compile`, `_support_torch_compile` (the wrapped `__init__` and `__call__`), `_mark_dynamic_inputs`, AOT load and save (`_try_load_aot_compiled_fn`, `save_aot_compiled_function`), `maybe_use_cudagraph_partition_wrapper`. |
| `wrapper.py` | `TorchCompileWithNoGuardsWrapper`. Calls `torch.compile(..., fullgraph=True, dynamic=False)` and drops Dynamo guards. Optional bytecode hook. |
| `backends.py` | `VllmBackend` (the custom Dynamo backend), `split_graph`, `SplitItem`, `PiecewiseCompileInterpreter`, `CompilerManager`, `make_compiler`, `wrap_with_cudagraph_if_needed`. |
| `piecewise_backend.py` | `PiecewiseBackend`. Holds one compiled callable per compile range for one submodule. Picks the range at run time. |
| `compiler_interface.py` | `CompilerInterface`, `InductorStandaloneAdaptor`, `InductorAdaptor`, `EagerAdaptor`. |
| `cuda_graph.py` | `CUDAGraphWrapper`, `CUDAGraphEntry`, `CUDAGraphOptions`. Captures and replays one graph per `BatchDescriptor`. |
| `breakable_cudagraph.py` | `BreakableCUDAGraphCapture`, `BreakableCUDAGraphWrapper`, `eager_break_during_capture`. One graph with eager "holes" for attention. |
| `cudagraph_pool.py` | `capture_pool`. Picks the memory pool for capture (cuMem pool in sleep mode). |
| `base_static_graph.py` | `AbstractStaticGraphWrapper` protocol. The interface a platform graph wrapper must follow. |
| `partition_rules.py` | `should_split` and helpers that match splitting ops. |
| `caching.py` | `VllmSerializableFunction`, `StandaloneCompiledArtifacts`, `reconstruct_serializable_fn_from_mega_artifact`, `compute_env_and_config_hashes`, `aot_compile_hash_factors`. |
| `codegen.py` | `generate_execution_code`, `compile_execution_fn`. Writes a plain Python function that calls the submodules in order. |
| `counter.py` | `CompilationCounter` (global counters, used by tests with `expect()`). |
| `monitor.py` | `monitor_torch_compile` (timing and logs), `monitor_profiling_run` (asserts no compile after warmup). |
| `depyf_compat.py` | Compatibility layer for the `depyf` debug dump tool. |

### vllm/compilation/passes/

| Path | Role |
|---|---|
| `pass_manager.py` | `PostGradPassManager`. Builds and runs the Inductor post-grad passes. |
| `inductor_pass.py` | `InductorPass` base class, `pass_context`, pass `uuid()` from source hash. |
| `vllm_inductor_pass.py` | vLLM base class for its passes. |
| `fx_utils.py` | FX graph helpers. |
| `fusion/` | Pattern-matching fusions: `rms_quant_fusion.py`, `act_quant_fusion.py`, `attn_quant_fusion.py`, `mla_attn_quant_fusion.py`, `allreduce_rms_fusion.py`, `add_rms_fusion.py`, `rope_kvcache_fusion.py`, `mla_rope_kvcache_cat_fusion.py`, `qk_norm_rope_fusion.py`, `qk_norm_rope_kvcache_fusion.py`, `rocm_aiter_fusion.py`, `muse_glimmer_*`, `matcher_utils.py`. |
| `ir/` | vLLM IR passes: `inplace_functionalization.py`, `lowering_pass.py`, `clone_elimination.py`, `utils.py`. |
| `utility/` | `fix_functionalization.py`, `noop_elimination.py`, `post_cleanup.py`, `split_coalescing.py`, `scatter_split_replace.py`. |

### Config, context, ops, IR and kernels

| Path | Role |
|---|---|
| `vllm/config/compilation.py` | `CompilationMode`, `CUDAGraphMode`, `PassConfig`, `DynamicShapesConfig`, `CUDAGraphCaptureDefaults`, `CompilationConfig`, capture-size grids. |
| `vllm/config/vllm.py` | `OptimizationLevel`, `OPTIMIZATION_LEVEL_00..03`, mode defaults, `_set_compile_ranges`. |
| `vllm/forward_context.py` | `BatchDescriptor`, `ForwardContext`, `set_forward_context`, `get_forward_context`. |
| `vllm/model_executor/custom_op.py` | `CustomOp`, `op_registry`, `op_registry_oot`, `PluggableLayer`. |
| `vllm/_custom_ops.py` | Python wrappers over `torch.ops._C`, `_C_cache_ops`, `_moe_C`, `_rocm_C`; fake (meta) kernels for compile. |
| `vllm/ir/` | vLLM IR: `op.py` (`IrOp`, `register_op`), `ops/` (`layernorm.py`, `activation.py`, `rotary_embedding.py`), `util.py`, `tolerances.py`. Marked deprecated. |
| `vllm/kernels/` | IR implementations: `vllm_c.py`, `aiter_ops.py`, `oink_ops.py`, `triton/`, `helion/` (config manager and registered Helion kernels). |
| `vllm/triton_utils/` | Triton import guard and placeholders (`importing.py`), OOT kernel overrides (`dispatcher.py`), `force_first_config.py`, `allocation.py`, `tensor_descriptor.py`. |
| `vllm/cute_utils/` | CuTe DSL helpers: dtype maps, `_tcgen05.py`, `cvt.py`, `mbarrier.py`, `ptx_mem.py`. |
| `vllm/tilelang_utils/` | Lazy TileLang import and `tilelang_jit`. |
| `vllm/v1/worker/gpu/cudagraph_utils.py` | `BatchExecutionDescriptor`, `CudaGraphManager`, `ModelCudaGraphManager`. |
| `vllm/v1/worker/gpu/dp_utils.py` | `dispatch_cg_and_sync_dp`. Syncs the graph choice across data-parallel ranks. |

### vllm/platforms/ and vllm/plugins/

| File | Role |
|---|---|
| `platforms/__init__.py` | Built-in detector functions, `resolve_current_platform_cls_qualname`, lazy `current_platform`. |
| `platforms/interface.py` | `PlatformEnum`, `Platform` base class. |
| `platforms/cuda.py` | `CudaPlatformBase`, `NvmlCudaPlatform`, `NonNvmlCudaPlatform`, `CudaPlatform`. |
| `platforms/rocm.py`, `rocm_device_memory.py` | `RocmPlatform` and a memory helper. |
| `platforms/xpu.py` | `XPUPlatformBase`, `ZesXPUPlatform`, `NonZesXPUPlatform`. |
| `platforms/cpu.py`, `zen_cpu.py` | `CpuPlatform`, `ZenCpuPlatform`. |
| `platforms/tpu.py` | Re-exports `TpuPlatform` from the external `tpu_inference` package. |
| `plugins/__init__.py` | `PLATFORM_PLUGINS_GROUP = "vllm.platform_plugins"`, `load_plugins_by_group`. |

### Build and csrc/

| Path | Role |
|---|---|
| `setup.py` | Picks `VLLM_TARGET_DEVICE`, defines `CMakeExtension`, `cmake_build_ext`, `precompiled_build_ext`, and the list `ext_modules`. |
| `CMakeLists.txt` | Arch lists, `find_package(Torch)`, CPU branch to `cmake/cpu_extension.cmake`, `define_extension_target` for `_C_stable_libtorch`, `_moe_C_stable_libtorch` and others. |
| `cmake/` | `cuda_archs.cmake`, `utils.cmake`, `cpu_extension.cmake`, `hipify.py`, `rocm_rdna_attn.cmake`, `external_projects/*.cmake` (flash attention, FlashMLA, DeepGEMM, Triton kernels, and others). |

| csrc kind | Files or folders |
|---|---|
| Op registration | `torch_bindings.cpp`, `ops.h`, `core/registration.h`, `moe/torch_bindings.cpp` |
| Core helpers | `core/` (scalar types, `cuda_compat.h`, vector dtypes), `dispatch_utils.h`, `cuda_utils*`, `type_convert.cuh`, `cutlass_extensions/` |
| Elementwise and norm | `activation_kernels.cu`, `layernorm_kernels.cu`, `layernorm_quant_kernels.cu`, `pos_encoding_kernels.cu` |
| KV cache | `cache_kernels.cu`, `cache_kernels_fused.cu`, nvfp4 KV-cache kernels |
| Attention | `attention/` (merge states, ROCm attention, `mla/`, `dsa/`, `dcp_utils/`) |
| MoE | `moe/` (top-k, align, permute, Marlin MoE) |
| Quantization | `quantization/` (AWQ, GPTQ, Marlin, Machete, FP4, FP8/INT8 W8A8, CUTLASS W4A8, Hadamard, fused quant) |
| Communication | `custom_all_reduce.cu`, `custom_all_reduce.cuh`, `custom_all_gather_reduce_scatter*` |
| Memory and IO | `cumem_allocator.cpp`, `fs_io.cpp`, `spinloop.cpp` |
| Sampling and embedding | `sampler.cu`, `vocab_parallel_embedding_kernels.cu`, `ngram_embedding_kernels.cu` |
| Model-specific fused kernels | `fused_*` files at top level, `dsv3_fused_a_gemm.cu`, `fp32_router_gemm*`, folders `kimi_k3/`, `qwen4_exp/`, `inkling2/`, `ergo/`, `gdn/`, `mamba/`, `beam/` |
| Other backends | `cpu/` (CPU kernels and ISA variants), `rocm/` (ROCm kernels, skinny GEMMs, quick reduce) |

## How it works, step by step

### 1. Marking a model for compile

A model class is decorated with `@support_torch_compile` (`decorators.py`). The decorator wraps `__init__` and `__call__`. In `__init__` it sets `do_not_compile`. This is true when the mode is not `VLLM_COMPILE` (or `DYNAMO_TRACE_ONCE`), or when the class is marked with `@ignore_torch_compile`. The decorator can take `dynamic_arg_dims`. If not given, it marks dim 0 of every tensor argument as dynamic.

`__call__` does these steps:

1. If `do_not_compile` is set, or Dynamo is already tracing, it calls the plain `forward`.
2. If the forward context sets `skip_compiled`, it calls the plain `forward`. Encoder-decoder steps with encoder inputs use this.
3. If an AOT (ahead-of-time) compiled function exists, it calls it. On the first call it tries to load one from disk with `_try_load_aot_compiled_fn`.
4. If already compiled, it calls `TorchCompileWithNoGuardsWrapper.__call__`.
5. Otherwise this is the first compile. It calls `_mark_dynamic_inputs`. It marks dim 0 of `forward_context.is_padding` as dynamic too. It patches Dynamo's `InliningInstructionTranslator.inline_call_`. The patch records every source file Dynamo reads into `compilation_config.traced_files`. These files feed the cache key. Then it compiles and runs the first call.

`VLLM_USE_AOT_COMPILE` is on by default when the compile cache is on (`envs.use_aot_compile`). With AOT, step 5 calls `self.aot_compile(...)` and saves the result.

### 2. Dynamo captures once and drops guards

`TorchCompileWithNoGuardsWrapper` (`wrapper.py`) calls `torch.compile(self.forward, fullgraph=True, dynamic=False, backend=..., options=...)`. `fullgraph=True` means no graph breaks are allowed. A *guard* is a check Dynamo runs before reusing a compiled graph. vLLM sets `guard_filter_fn` to `torch.compiler.skip_all_guards_unsafe`. So vLLM never re-traces. With `DynamicShapesConfig.evaluate_guards`, it keeps only shape-environment guards.

The batch dimension is dynamic. `_mark_dynamic_inputs` calls `torch._dynamo.mark_dynamic` for `DynamicShapesType.BACKED` (the default). It calls `mark_unbacked` for `UNBACKED`. `BACKED_SIZE_OBLIVIOUS` sets the FX flag `backed_size_oblivious`. So one trace serves every batch size.

With `VLLM_USE_BYTECODE_HOOK` (default on), a bytecode hook saves the compiled bytecode. Later calls swap `forward.__code__` to it (`_dispatch_to_compiled_code`). This skips Dynamo's frame evaluation. The hook raises an error if `forward` changes module buffers while CUDA graphs are on.

### 3. VllmBackend: hash, split, compile

Dynamo hands the FX graph to `VllmBackend.__call__` (`backends.py`). One `VllmBackend` can be called only once. The steps are:

1. **Hash.** It builds a hash from four groups. The groups are environment factors (`envs.compile_factors`), config factors (`vllm_config.compile_factors`), the content hash of all traced files, and compiler factors.
2. **Cache dir.** The dir is `VLLM_CACHE_ROOT/torch_compile_cache/<hash[:10]>/rank_<rank>_<dp_rank>/<prefix>`. The prefix is the model tag, for example `backbone` or `eagle_head` (`set_model_tag`).
3. **Post-pass setup.** `configure_post_pass` puts `VllmIRInplaceFunctionalizationPass` in Inductor's pre-grad slot. It puts the `PostGradPassManager` in the slot named by `current_platform.pass_key` (`post_grad_custom_post_pass`).
4. **Split.** `split_graph` cuts the graph at splitting ops (section 4).
5. **Compile pieces.** `PiecewiseCompileInterpreter` runs the split module on fake tensors. For each submodule that is not a splitting op, it builds a `PiecewiseBackend`. It then wraps it in a CUDA graph wrapper if needed.
6. **Stitch.** `codegen.py` writes a plain Python function that calls the submodules in order. This replaces the slower FX interpreter at run time.
7. **Return.** It returns a `VllmSerializableFunction` (`caching.py`). This object can be saved for AOT load.

### 4. Piecewise split at attention

`split_graph` first calls `_decompose_size_nodes`. Then it walks the nodes and gives each one a subgraph id. Each splitting op starts a new subgraph. Consecutive splitting ops stay together. A `getitem` node stays with its producer. Empty subgraphs are merged (`_merge_empty_only_subgraphs`). Then `torch.fx.passes.split_module.split_module(keep_original_order=True)` builds the submodules. Each result is a `SplitItem(submod_name, graph_id, is_splitting_graph, graph)`.

`should_split` (`partition_rules.py`) matches a node target against the list `splitting_ops`. The default list is `CompilationConfig._attention_ops`. It holds `vllm::unified_attention_with_output`, `vllm::unified_mla_attention_with_output`, Mamba and linear-attention ops, `vllm::sparse_attn_indexer` and others. `set_splitting_ops_for_v1` copies it. Without Inductor graph partition, it also adds `vllm::unified_kv_cache_update` and `vllm::unified_mla_kv_cache_update`. In that case it turns off `fuse_rope_kvcache` and `fuse_qk_norm_rope_kvcache`.

**Why attention stays outside piecewise graphs.** Attention kernels depend on per-batch metadata. Examples are sequence lengths, block tables and the split between prefill and decode. This metadata changes shape and content with each batch. Many attention backends also cannot run inside a CUDA graph for mixed batches. So piecewise mode records graphs only for the dense parts (norms, linear layers, MLP). Attention runs eagerly between them. The pieces between attention calls take only token-shaped tensors. These are safe to pad and replay.

<figure class="dg">
<svg viewBox="0 0 500 306" role="img" aria-label="split_graph cuts the traced graph at attention ops. Pieces 0, 2 and 4 hold norms, projections and MLP and are compiled and graphed. Pieces 1 and 3 are the attention op, run eagerly, and read their metadata from the ForwardContext."><title>split_graph cuts the traced graph at attention ops. Pieces 0, 2 and 4 hold norms, projections and MLP and are compiled and graphed. Pieces 1 and 3 are the attention op, run eagerly, and read their metadata from the ForwardContext.</title><desc>Each attention op starts a new piece and the next node starts another. Only the dense pieces get graphs; attention reads its changing metadata from the forward context.</desc>
<defs><marker id="vl11aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl11ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono m" x="16" y="41">id 0</text>
<rect class="bxa" x="60" y="20" width="270" height="32" rx="5"/><text class="s" x="195" y="41" text-anchor="middle">embed, norm, qkv_proj, rope</text>
<path class="ln" d="M195,52 V66" marker-end="url(#vl11aa)"/>
<text class="s mono m" x="16" y="89">id 1</text>
<rect class="bxw" x="60" y="68" width="270" height="32" rx="5"/><text class="s mono" x="195" y="89" text-anchor="middle">unified_attention_with_output</text>
<path class="ln" d="M195,100 V114" marker-end="url(#vl11aa)"/>
<text class="s mono m" x="16" y="137">id 2</text>
<rect class="bxa" x="60" y="116" width="270" height="32" rx="5"/><text class="s" x="195" y="137" text-anchor="middle">o_proj, norm, mlp, norm, qkv, rope</text>
<path class="ln" d="M195,148 V162" marker-end="url(#vl11aa)"/>
<text class="s mono m" x="16" y="185">id 3</text>
<rect class="bxw" x="60" y="164" width="270" height="32" rx="5"/><text class="s mono" x="195" y="185" text-anchor="middle">unified_attention_with_output</text>
<path class="ln" d="M195,196 V210" marker-end="url(#vl11aa)"/>
<text class="s mono m" x="16" y="233">id 4</text>
<rect class="bxa" x="60" y="212" width="270" height="32" rx="5"/><text class="s" x="195" y="233" text-anchor="middle">o_proj, norm, mlp, …</text>
<rect class="bx" x="360" y="100" width="130" height="48" rx="5"/><text class="s" x="425" y="120" text-anchor="middle">ForwardContext</text><text class="s mono m" x="425" y="138" text-anchor="middle">attn_metadata</text>
<path class="la dash" d="M360,112 L332,86" marker-end="url(#vl11ab)"/>
<path class="la dash" d="M360,136 L332,178" marker-end="url(#vl11ab)"/>
<rect class="bxa" x="16" y="258" width="14" height="14"/><text class="s" x="38" y="270">compiled by Inductor, CUDA graph per size</text>
<rect class="bxw" x="16" y="280" width="14" height="14"/><text class="s" x="38" y="292">splitting op: runs eager, outside graphs</text>
</svg>
<figcaption>Each attention op starts a new piece and the next node starts another. Only the dense pieces get graphs; attention reads its changing metadata from the forward context.</figcaption>
</figure>

There is a second way to split. With `use_inductor_graph_partition=True`, Dynamo does not split. Inductor partitions the graph itself. `maybe_use_cudagraph_partition_wrapper` registers a CUDA graph wrapper through `torch._inductor.utils.set_customized_partition_wrappers`.

### 5. Compile ranges and Inductor

vLLM compiles each piece for *compile ranges*, not for one shape. `get_compile_ranges()` turns `compile_ranges_endpoints` into ranges like `Range(start, end)`. `VllmConfig._set_compile_ranges` sets the end at `max_num_batched_tokens`. It adds endpoints for fusions that only work up to a size. Examples are the all-reduce + RMSNorm fusion size limit and `rope_kvcache_fusion_max_token_num` (default 256). Sizes in `compile_sizes` become single-size ranges. They take priority.

`PiecewiseBackend` compiles all ranges up front (`compile_all_ranges`), or loads them from cache (`load_all_ranges`). At run time it reads the token count from the input at `sym_shape_indices[0]`. Then `find_compile_range` returns the exact-size entry if one exists, else the range that holds the size. For single sizes, Inductor gets concrete example inputs (`create_concrete_args`). Max autotune and coordinate descent tuning are on only for single sizes.

<figure class="dg">
<svg viewBox="0 0 500 290" role="img" aria-label="A token-count axis from 1 to max_num_batched_tokens, cut at 256 by the RoPE plus KV cache fusion limit into Range A and Range B, with an exact size 4 from compile_sizes. At run time n equal 4 uses the exact entry, n equal 100 uses Range A and n equal 1000 uses Range B."><title>A token-count axis from 1 to max_num_batched_tokens, cut at 256 by the RoPE plus KV cache fusion limit into Range A and Range B, with an exact size 4 from compile_sizes. At run time n equal 4 uses the exact entry, n equal 100 uses Range A and n equal 1000 uses Range B.</title><desc>Example settings: a fusion limit splits the token axis into two ranges, and an exact compile size wins over the range that holds it.</desc>
<text class="s ac" x="129" y="22" text-anchor="middle">RoPE+KV cache fusion on</text>
<path class="la" d="M40,36 V30 H218 V36"/>
<rect class="bxa" x="40" y="44" width="178" height="28" rx="4"/><text class="s" x="129" y="63" text-anchor="middle">Range A</text>
<rect class="bxa" x="222" y="44" width="248" height="28" rx="4"/><text class="s" x="346" y="63" text-anchor="middle">Range B</text>
<line class="ln" x1="40" y1="90" x2="470" y2="90"/>
<path class="ln" d="M40,84 V96 M220,84 V96 M470,84 V96"/>
<circle class="fo" cx="70" cy="90" r="6"/>
<text class="s" x="40" y="112" text-anchor="middle">1</text><text class="s ok" x="70" y="112" text-anchor="middle">4</text><text class="s" x="220" y="112" text-anchor="middle">256</text>
<text class="s" x="480" y="112" text-anchor="end">max_num_batched_tokens</text>
<text class="s m" x="220" y="130" text-anchor="middle">fusion limit</text>
<text class="s m" x="16" y="152">token count (not to scale); dot = compile_sizes [4]</text>
<line class="gr" x1="16" y1="166" x2="484" y2="166"/>
<text class="s" x="16" y="188">at run time: find_compile_range(n)</text>
<text class="s mono" x="16" y="210">n = 4 → exact entry Range(4, 4)</text>
<text class="s mono" x="16" y="230">n = 100 → Range A</text>
<text class="s mono" x="16" y="250">n = 1000 → Range B</text>
<text class="s m" x="16" y="278">exact sizes: concrete inputs, max autotune</text>
</svg>
<figcaption>Example settings: a fusion limit splits the token axis into two ranges, and an exact compile size wins over the range that holds it.</figcaption>
</figure>

All compilation finishes in warmup. `monitor_profiling_run` asserts that no backend compile happens after it.

`make_compiler` (`compiler_interface.py`) picks the compiler:

| Compiler | When | Notes |
|---|---|---|
| `InductorStandaloneAdaptor` | `VLLM_USE_STANDALONE_COMPILE=1` (default) and backend `inductor` | Uses `torch._inductor.standalone_compile`. |
| `InductorAdaptor` | Standalone compile off | Older Inductor path. |
| `EagerAdaptor` | Backend `eager` | Returns the graph as is. |
| `current_platform.get_compile_backend()` | Other backend names | Platform-specific backend. |

`CompilerManager.compile` has an in-memory dedup. Isomorphic submodules (for example identical decoder layers) share one compiled artifact.

### 6. Fusion passes

`PostGradPassManager` (`passes/pass_manager.py`) runs inside Inductor after autograd lowering. The order is:

1. Configured passes. Each pass is checked with `is_applicable_for_range(compile_range)`.
2. `post_cleanup`.
3. vLLM IR lowering (`VllmIRLoweringPass`).
4. Optional no-op elimination, then `UnsafeCloneEliminationPass`.
5. `post_cleanup` again.
6. `FixFunctionalizationPass`.

`configure()` adds passes from `PassConfig` flags. Examples are `RMSNormQuantFusionPass` (`fuse_norm_quant`), `ActivationQuantFusionPass` (`fuse_act_quant`), `AllReduceFusionPass` (`fuse_allreduce_rms`), `RopeKVCacheFusionPass` (`fuse_rope_kvcache`), `AttnQuantFusionPass` (`fuse_attn_quant`) and `QKNormRoPEFusionPass` (`enable_qk_norm_rope_fusion`). The pass manager `uuid()` hashes the pass config, every pass uuid and the compile range. An `InductorPass` uuid is a hash of its own source code. So a pass edit invalidates the cache.

The fusions work on custom ops in the graph. So with Inductor, `custom_ops` defaults to `"none"`. Native PyTorch code goes into the graph. Inductor and the passes then see it and fuse it.

### 7. vLLM IR

vLLM IR (`vllm/ir/`) is a small set of ops with several kernel providers. The ops are `rms_norm`, `fused_add_rms_norm`, `rotary_embedding`, `rotary_embedding_query_only` and `gelu_and_mul_sparse`. `register_op` creates an `IrOp`. The op is registered in the `vllm_ir` torch library as `CompositeExplicitAutograd`. So Dynamo sees it as one opaque node. The native implementation is the reference. `register_impl(provider, ...)` adds others. Providers live in `vllm/kernels/`: `vllm_c` (calls `torch.ops._C.rms_norm`), `aiter`, `oink`, Triton and Helion. `IrOp.dispatch()` walks `KernelConfig.ir_op_priority`. The platform gives the default list with `get_default_ir_op_priority`. `VllmIRLoweringPass` replaces IR nodes with the chosen kernel during compile. The code marks vLLM IR as deprecated and "being removed".

### 8. CUDA graph modes

`CUDAGraphMode` (`config/compilation.py`) has five values.

| Value | Meaning |
|---|---|
| `NONE` | No graphs. |
| `PIECEWISE` | Graphs for the pieces between attention ops. Attention runs eagerly. |
| `FULL` | One graph for the whole forward pass, attention included. |
| `FULL_DECODE_ONLY` | `(FULL, NONE)`. Full graphs for uniform decode batches. No graphs for mixed batches. |
| `FULL_AND_PIECEWISE` | `(FULL, PIECEWISE)`. Full graphs for uniform decode. Piecewise graphs for mixed batches. Default at O2. |

A tuple value means "decode mode, mixed mode". `decode_mode()` and `mixed_mode()` read the parts. `separate_routine()` is true for tuples.

<figure class="dg">
<svg viewBox="0 0 500 404" role="img" aria-label="A grid of the five CUDAGraphMode values against decode batches and mixed batches: NONE uses none for both, PIECEWISE piecewise for both, FULL full for both, FULL_DECODE_ONLY full then none, FULL_AND_PIECEWISE full then piecewise. Below, strips show a full graph, piecewise graphs with eager attention between, and no graph."><title>A grid of the five CUDAGraphMode values against decode batches and mixed batches: NONE uses none for both, PIECEWISE piecewise for both, FULL full for both, FULL_DECODE_ONLY full then none, FULL_AND_PIECEWISE full then piecewise. Below, strips show a full graph, piecewise graphs with eager attention between, and no graph.</title><desc>A tuple mode picks one graph kind for uniform decode batches and another for mixed batches; the default uses a full graph for decode and piecewise graphs otherwise.</desc>
<text class="h" x="285" y="30" text-anchor="middle">decode batch</text><text class="h" x="425" y="30" text-anchor="middle">mixed batch</text>
<text class="s mono" x="16" y="68">NONE</text>
<rect class="bx" x="220" y="46" width="130" height="36" rx="5"/><text class="m" x="285" y="69" text-anchor="middle">none</text>
<rect class="bx" x="360" y="46" width="130" height="36" rx="5"/><text class="m" x="425" y="69" text-anchor="middle">none</text>
<text class="s mono" x="16" y="110">PIECEWISE</text>
<rect class="bxa" x="220" y="88" width="130" height="36" rx="5"/><text  x="285" y="111" text-anchor="middle">piecewise</text>
<rect class="bxa" x="360" y="88" width="130" height="36" rx="5"/><text  x="425" y="111" text-anchor="middle">piecewise</text>
<text class="s mono" x="16" y="152">FULL</text>
<rect class="bxo" x="220" y="130" width="130" height="36" rx="5"/><text  x="285" y="153" text-anchor="middle">full</text>
<rect class="bxo" x="360" y="130" width="130" height="36" rx="5"/><text  x="425" y="153" text-anchor="middle">full</text>
<text class="s mono" x="16" y="194">FULL_DECODE_ONLY</text>
<rect class="bxo" x="220" y="172" width="130" height="36" rx="5"/><text  x="285" y="195" text-anchor="middle">full</text>
<rect class="bx" x="360" y="172" width="130" height="36" rx="5"/><text class="m" x="425" y="195" text-anchor="middle">none</text>
<text class="s mono" x="16" y="229">FULL_AND_PIECEWISE</text><text class="s ac" x="16" y="245">default at O2</text>
<rect class="bxo" x="220" y="214" width="130" height="36" rx="5"/><text  x="285" y="237" text-anchor="middle">full</text>
<rect class="bxa" x="360" y="214" width="130" height="36" rx="5"/><text  x="425" y="237" text-anchor="middle">piecewise</text>
<line class="gr" x1="16" y1="266" x2="490" y2="266"/>
<text class="s mono" x="16" y="294">full</text><rect class="bxo" x="110" y="278" width="220" height="24" rx="4"/><text class="s" x="220" y="295" text-anchor="middle">one graph, attention inside</text>
<text class="s mono" x="16" y="328">piecewise</text>
<rect class="bxa" x="110" y="312" width="60" height="24" rx="4"/><text class="s" x="140" y="329" text-anchor="middle">graph</text>
<rect class="bxw" x="174" y="312" width="44" height="24" rx="4"/><text class="s" x="196" y="329" text-anchor="middle">attn</text>
<rect class="bxa" x="222" y="312" width="60" height="24" rx="4"/><text class="s" x="252" y="329" text-anchor="middle">graph</text>
<rect class="bxw" x="286" y="312" width="44" height="24" rx="4"/><text class="s" x="308" y="329" text-anchor="middle">attn</text>
<text class="s mono" x="16" y="362">none</text><rect class="bx" x="110" y="346" width="220" height="24" rx="4"/><text class="s m" x="220" y="363" text-anchor="middle">eager kernel launches</text>
<text class="s m" x="16" y="394">tuple value = (decode mode, mixed mode)</text>
</svg>
<figcaption>A tuple mode picks one graph kind for uniform decode batches and another for mixed batches; the default uses a full graph for decode and piecewise graphs otherwise.</figcaption>
</figure>

`resolve_cudagraph_mode_and_sizes` lowers the mode if the attention backend cannot support it. It reads `AttentionCGSupport` (`ALWAYS`, `UNIFORM_BATCH`, `UNIFORM_SINGLE_TOKEN_DECODE`, `NEVER`). Other rules apply too. If `splitting_ops` is empty, `PIECEWISE` becomes `NONE` and `FULL_AND_PIECEWISE` becomes `FULL`. DeepEP high-throughput with DP > 1 forces `NONE`. CPU sets no capture sizes.

### 9. Capture sizes and padding

Graphs are recorded for a fixed list of sizes. The default grids are in `config/compilation.py`. `prefill_cudagraph_capture_grid` holds token counts: 1, 2, 4, then steps of 8, and larger steps up to 8192. `decode_cudagraph_capture_grid` holds request counts. A platform can override the grids. Users can set `prefill_cudagraph_capture_token_sizes`, `decode_cudagraph_capture_request_sizes` and the matching `max_*` limits. `cudagraph_capture_sizes` and `max_cudagraph_capture_size` still exist but are deprecated with model runner V2.

At run time the real batch rarely matches a captured size. So vLLM *pads*. It picks the smallest captured size that is at least the real token count. It fills the extra rows with dummy data. The extra rows are marked in `is_padding`. The output is sliced back to the real count. The persistent input buffers are large enough for the largest size. So padding is just a wider slice of the same memory.

<figure class="dg">
<svg viewBox="0 0 500 346" role="img" aria-label="Captured sizes 1, 2, 4, 8, 16, 24, 32. A real batch of 13 tokens uses the 16 graph. Rows 0 to 12 hold real tokens and rows 13 to 15 are padding marked in is_padding. The graph replays all 16 rows and the output is sliced to the first 13."><title>Captured sizes 1, 2, 4, 8, 16, 24, 32. A real batch of 13 tokens uses the 16 graph. Rows 0 to 12 hold real tokens and rows 13 to 15 are padding marked in is_padding. The graph replays all 16 rows and the output is sliced to the first 13.</title><desc>A 13-token batch rides the 16-token graph: three dummy rows are computed and then sliced away.</desc>
<defs><marker id="vl11da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl11db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="16" y="22">captured token sizes (start of the grid)</text>
<rect class="bx" x="16" y="32" width="52" height="28" rx="4"/><text class="mono" x="42" y="51" text-anchor="middle">1</text>
<rect class="bx" x="74" y="32" width="52" height="28" rx="4"/><text class="mono" x="100" y="51" text-anchor="middle">2</text>
<rect class="bx" x="132" y="32" width="52" height="28" rx="4"/><text class="mono" x="158" y="51" text-anchor="middle">4</text>
<rect class="bx" x="190" y="32" width="52" height="28" rx="4"/><text class="mono" x="216" y="51" text-anchor="middle">8</text>
<rect class="bxo" x="248" y="32" width="52" height="28" rx="4"/><text class="mono" x="274" y="51" text-anchor="middle">16</text>
<rect class="bx" x="306" y="32" width="52" height="28" rx="4"/><text class="mono" x="332" y="51" text-anchor="middle">24</text>
<rect class="bx" x="364" y="32" width="52" height="28" rx="4"/><text class="mono" x="390" y="51" text-anchor="middle">32</text>
<rect class="bx" x="422" y="32" width="52" height="28" rx="4"/><text class="m" x="448" y="51" text-anchor="middle">…</text>
<path class="lo" d="M274,76 V64" marker-end="url(#vl11db)"/>
<text class="s" x="16" y="90">real batch: 13 tokens → smallest size ≥ 13 is 16</text>
<rect class="bxa" x="40" y="110" width="26" height="30"/>
<rect class="bxa" x="66" y="110" width="26" height="30"/>
<rect class="bxa" x="92" y="110" width="26" height="30"/>
<rect class="bxa" x="118" y="110" width="26" height="30"/>
<rect class="bxa" x="144" y="110" width="26" height="30"/>
<rect class="bxa" x="170" y="110" width="26" height="30"/>
<rect class="bxa" x="196" y="110" width="26" height="30"/>
<rect class="bxa" x="222" y="110" width="26" height="30"/>
<rect class="bxa" x="248" y="110" width="26" height="30"/>
<rect class="bxa" x="274" y="110" width="26" height="30"/>
<rect class="bxa" x="300" y="110" width="26" height="30"/>
<rect class="bxa" x="326" y="110" width="26" height="30"/>
<rect class="bxa" x="352" y="110" width="26" height="30"/>
<rect class="bxw" x="378" y="110" width="26" height="30"/>
<rect class="bxw" x="404" y="110" width="26" height="30"/>
<rect class="bxw" x="430" y="110" width="26" height="30"/>
<text class="s m" x="53" y="156" text-anchor="middle">0</text>
<text class="s m" x="365" y="156" text-anchor="middle">12</text>
<text class="s m" x="391" y="156" text-anchor="middle">13</text>
<text class="s m" x="443" y="156" text-anchor="middle">15</text>
<text class="s ac" x="209" y="178" text-anchor="middle">real rows</text>
<text class="s wa" x="417" y="178" text-anchor="middle">is_padding = True</text>
<path class="ln" d="M300,184 V204" marker-end="url(#vl11da)"/>
<rect class="bx" x="150" y="206" width="300" height="32" rx="5"/><text x="300" y="227" text-anchor="middle">graph replay on all 16 rows</text>
<path class="ln" d="M300,238 V258" marker-end="url(#vl11da)"/>
<rect class="bxo" x="150" y="260" width="300" height="32" rx="5"/><text x="300" y="281" text-anchor="middle">output[:13] → real tokens</text>
<text class="s m" x="16" y="318">static buffers are sized for the largest size;</text>
<text class="s m" x="16" y="336">padding is only a wider slice of the same memory</text>
</svg>
<figcaption>A 13-token batch rides the 16-token graph: three dummy rows are computed and then sliced away.</figcaption>
</figure>

### 10. Capture and replay in model runner V2

`CudaGraphManager` (`vllm/v1/worker/gpu/cudagraph_utils.py`) owns graph choice and FULL graphs. The old `CudagraphDispatcher` no longer exists.

- **Descriptors.** Each captured graph has a `BatchExecutionDescriptor`. It holds `cg_mode`, `num_tokens`, `num_reqs`, `uniform_token_count`, `max_query_len`, `num_active_loras` and `num_ubatches`.
- **Capture.** `capture()` records PIECEWISE graphs first, then FULL graphs. A FULL graph that is no wider than the PIECEWISE ones reuses the same memory pool. For PIECEWISE, it runs the model under `set_forward_context` with a `BatchDescriptor`. The `CUDAGraphWrapper` objects inside the compiled model see the mode and capture their pieces. For FULL, the manager itself creates `torch.cuda.CUDAGraph()` and records the whole forward with `torch.cuda.graph(graph, pool, stream)`.
- **Dispatch.** `dispatch()` returns the smallest compatible captured descriptor. For uniform decode it tries the decode table first. If nothing fits, it returns `cg_mode=NONE`. `dispatch_cg_and_sync_dp` (`dp_utils.py`) makes all data-parallel ranks agree.
- **Replay.** In `model_runner.py`, a FULL descriptor calls `run_fullgraph(desc)`. It replays and returns `hidden_states[:num_tokens]`. A PIECEWISE descriptor calls `run_pw_graph`, which calls the compiled model. The piece wrappers then replay.

`CUDAGraphWrapper` (`compilation/cuda_graph.py`) is the per-piece capture tool. It keys graphs on `forward_context.batch_descriptor`. It does not copy inputs. The caller must pass the same static buffers at capture and replay. In debug logging, it checks that input addresses did not change. The output is kept as a weak reference (`weak_ref_tensors`) to save memory. Only the first piece logs, and only non-first pieces disable garbage collection during capture (`CUDAGraphOptions`). The memory pool comes from `current_platform.get_global_graph_pool()`.

`BreakableCUDAGraphWrapper` (`breakable_cudagraph.py`) is an option (`use_breakable_cudagraph`). It records one model graph made of segments. Ops marked with `@eager_break_during_capture` end a segment, run eagerly and start a new segment. Replay runs the segments and the eager ops in order.

### 11. Forward context

`set_forward_context` (`forward_context.py`) sets a global `ForwardContext` for one forward pass. Layers read it with `get_forward_context()`. Attention layers get their metadata here, not through graph inputs. This is why attention can sit outside the graph. The context also carries `cudagraph_runtime_mode` and `batch_descriptor`, which the graph wrappers read. It builds `DPMetadata` when data parallelism is on. It calls `current_platform.set_additional_forward_context` for device hooks.

### 12. Platforms and detection

`vllm/platforms/__init__.py` has one detector function per built-in platform: `tpu_platform_plugin`, `cuda_platform_plugin`, `rocm_platform_plugin`, `xpu_platform_plugin` and `cpu_platform_plugin`. Each returns a class qualname or `None`. The CUDA detector uses NVML to count devices. The ROCm detector uses `amdsmi`. The XPU detector uses `torch.xpu.is_available()`. The CPU detector checks `VLLM_TARGET_DEVICE=cpu`, a `cpu` tag in the version, or macOS.

`resolve_current_platform_cls_qualname` works like this. An explicit CPU target wins first. Then it loads out-of-tree (OOT) plugins from the entry point group `vllm.platform_plugins`. If one OOT plugin returns a class, it wins over built-ins. If two or more activate, it raises `RuntimeError`. Then it runs the built-in detectors. If none matches, it uses `UnspecifiedPlatform`. `current_platform` is lazy. The module `__getattr__` builds it on first access. So a plugin can import `Platform` without a cycle.

<figure class="dg">
<svg viewBox="0 0 500 324" role="img" aria-label="Platform detection. An explicit CPU target gives CpuPlatform. Else, out-of-tree plugins that return a class: one wins, two or more raise RuntimeError. With none, built-in detectors run; one match gives that platform, else UnspecifiedPlatform."><title>Platform detection. An explicit CPU target gives CpuPlatform. Else, out-of-tree plugins that return a class: one wins, two or more raise RuntimeError. With none, built-in detectors run; one match gives that platform, else UnspecifiedPlatform.</title><desc>An out-of-tree plugin beats the built-in detectors, but only one plugin may claim the machine.</desc>
<defs><marker id="vl11ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="16" width="264" height="34" rx="5"/><text class="s" x="148" y="37" text-anchor="middle">explicit CPU target?</text>
<path class="ln" d="M280,33 H328" marker-end="url(#vl11ea)"/><text class="s m" x="304" y="27" text-anchor="middle">yes</text>
<rect class="bxo" x="330" y="16" width="160" height="34" rx="5"/><text class="s mono" x="410" y="37" text-anchor="middle">CpuPlatform</text>
<path class="ln" d="M148,50 V84" marker-end="url(#vl11ea)"/><text class="s m" x="156" y="72">no</text>
<rect class="bxa" x="16" y="86" width="264" height="48" rx="5"/><text class="s" x="148" y="106" text-anchor="middle">OOT plugins that return a class</text><text class="s mono m" x="148" y="124" text-anchor="middle">vllm.platform_plugins</text>
<path class="ln" d="M280,100 H328" marker-end="url(#vl11ea)"/><text class="s m" x="304" y="94" text-anchor="middle">1</text>
<rect class="bxo" x="330" y="84" width="160" height="30" rx="5"/><text class="s" x="410" y="104" text-anchor="middle">that OOT platform</text>
<path class="ln" d="M280,122 L328,138" marker-end="url(#vl11ea)"/><text class="s m" x="292" y="146" text-anchor="middle">≥ 2</text>
<rect class="bxw" x="330" y="124" width="160" height="30" rx="5"/><text class="s mono wa" x="410" y="144" text-anchor="middle">RuntimeError</text>
<path class="ln" d="M148,134 V168" marker-end="url(#vl11ea)"/><text class="s m" x="156" y="156">0</text>
<rect class="bxa" x="16" y="170" width="264" height="48" rx="5"/><text class="s" x="148" y="190" text-anchor="middle">built-in detectors</text><text class="s mono m" x="148" y="208" text-anchor="middle">tpu cuda rocm xpu cpu</text>
<path class="ln" d="M280,194 H328" marker-end="url(#vl11ea)"/><text class="s m" x="304" y="186" text-anchor="middle">1</text>
<rect class="bxo" x="330" y="178" width="160" height="32" rx="5"/><text class="s" x="410" y="199" text-anchor="middle">that platform</text>
<path class="ln" d="M148,218 V250" marker-end="url(#vl11ea)"/><text class="s m" x="156" y="238">else</text>
<rect class="bxw" x="16" y="252" width="264" height="32" rx="5"/><text class="s mono" x="148" y="273" text-anchor="middle">UnspecifiedPlatform</text>
<text class="s m" x="16" y="312">current_platform is built lazily, on first access</text>
</svg>
<figcaption>An out-of-tree plugin beats the built-in detectors, but only one plugin may claim the machine.</figcaption>
</figure>

The `Platform` class (`interface.py`) is the hardware contract. Important members are in the table in "Key data structures". `Platform.__getattr__` falls back to `torch.<device_type>`. So `current_platform.synchronize()` works on CUDA and XPU.

TPU support is external. `vllm/platforms/tpu.py` only re-exports `TpuPlatform` from `tpu_inference`.

The CPU platform changes compile settings in `check_and_update_config`. It sets no capture sizes. It changes `VLLM_COMPILE` to `DYNAMO_TRACE_ONCE` with the Inductor C++ backend. LoRA on CPU forces mode `NONE`.

### 13. How a new hardware platform plugs in

1. Write a `Platform` subclass with `_enum = PlatformEnum.OOT`. Set `device_name`, `device_type`, `dispatch_key` and `dist_backend`.
2. Implement hooks such as `get_attn_backend_cls`, `check_and_update_config`, `get_compile_backend`, `get_static_graph_wrapper_cls`, `get_global_graph_pool` and `import_kernels`.
3. Write a function that returns the class qualname when the hardware is present, else `None`.
4. Register that function as an entry point in the group `vllm.platform_plugins`.
5. Register device kernels for layers with `CustomOp.register_oot`. The layer then uses `forward_oot`.
6. Optionally register Triton kernel overrides (`register_triton_kernel_overrides`, `triton_utils/dispatcher.py`).

`VLLM_PLUGINS` limits which plugins load.

### 14. CustomOp dispatch

`CustomOp` (`model_executor/custom_op.py`) is a `nn.Module` base class. `@CustomOp.register("name")` adds a class to `op_registry`. `CustomOp.register_oot` adds an OOT replacement to `op_registry_oot`. `CustomOp.__new__` swaps in the OOT class if one exists.

`dispatch_forward` runs once at construction. If the op is disabled, it uses `forward_native`. Else it picks by platform: ROCm uses `forward_hip`, CPU uses `forward_cpu`, TPU uses `forward_tpu`, XPU uses `forward_xpu`, OOT uses `forward_oot`, and others use `forward_cuda`. `forward_hip` defaults to `forward_cuda`. The others default to `forward_native`.

`enabled()` reads `compilation_config.custom_ops`. `"+rms_norm"` turns one op on. `"-rms_norm"` turns one off. `"all"` or `"none"` sets the default. With Inductor the default is `"none"`. So under compile most ops use `forward_native` and Inductor generates the kernel. Without Inductor the default is `"all"`.

<figure class="dg">
<svg viewBox="0 0 500 342" role="img" aria-label="CustomOp dispatch. If the op is not enabled by custom_ops, it uses forward_native and Inductor writes the kernel. If enabled, the platform picks the method: ROCm forward_hip, CPU forward_cpu, TPU forward_tpu, XPU forward_xpu, OOT forward_oot, CUDA and others forward_cuda. forward_hip falls back to forward_cuda, the others to forward_native."><title>CustomOp dispatch. If the op is not enabled by custom_ops, it uses forward_native and Inductor writes the kernel. If enabled, the platform picks the method: ROCm forward_hip, CPU forward_cpu, TPU forward_tpu, XPU forward_xpu, OOT forward_oot, CUDA and others forward_cuda. forward_hip falls back to forward_cuda, the others to forward_native.</title><desc>The choice is made once, when the layer is built. Under Inductor most ops are off, so the native PyTorch code goes into the graph and gets fused.</desc>
<defs><marker id="vl11fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="vl11fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="14" width="260" height="46" rx="5"/><text class="h" x="250" y="34" text-anchor="middle">enabled()?</text><text class="s m" x="250" y="52" text-anchor="middle">reads custom_ops</text>
<path class="ln" d="M170,60 L92,98" marker-end="url(#vl11fa)"/><text class="s m" x="118" y="74" text-anchor="end">no</text>
<rect class="bxo" x="16" y="100" width="140" height="32" rx="5"/><text class="s mono" x="86" y="121" text-anchor="middle">forward_native</text>
<text class="s m" x="16" y="154">Inductor default:</text><text class="s mono m" x="16" y="172">custom_ops = none</text>
<text class="s m" x="16" y="196">Inductor writes</text><text class="s m" x="16" y="214">the kernel</text>
<path class="la" d="M330,60 V86" marker-end="url(#vl11fb)"/><text class="s m" x="338" y="78">yes</text>
<text class="s m" x="184" y="104">platform</text><text class="s m" x="280" y="104">method</text><text class="s m" x="404" y="104">fallback</text>
<rect class="bx" x="176" y="112" width="314" height="26" rx="4"/><text class="s" x="184" y="130">ROCm</text><text class="s mono" x="280" y="130">forward_hip</text><text class="s" x="404" y="130">= cuda</text>
<rect class="bx" x="176" y="142" width="314" height="26" rx="4"/><text class="s" x="184" y="160">CPU</text><text class="s mono" x="280" y="160">forward_cpu</text><text class="s" x="404" y="160">= native</text>
<rect class="bx" x="176" y="172" width="314" height="26" rx="4"/><text class="s" x="184" y="190">TPU</text><text class="s mono" x="280" y="190">forward_tpu</text><text class="s" x="404" y="190">= native</text>
<rect class="bx" x="176" y="202" width="314" height="26" rx="4"/><text class="s" x="184" y="220">XPU</text><text class="s mono" x="280" y="220">forward_xpu</text><text class="s" x="404" y="220">= native</text>
<rect class="bx" x="176" y="232" width="314" height="26" rx="4"/><text class="s" x="184" y="250">OOT</text><text class="s mono" x="280" y="250">forward_oot</text><text class="s" x="404" y="250">= native</text>
<rect class="bxa" x="176" y="262" width="314" height="26" rx="4"/><text class="s" x="184" y="280">CUDA, other</text><text class="s mono" x="280" y="280">forward_cuda</text><text class="s m" x="404" y="280">–</text>
<text class="s m" x="16" y="314">fallback: what the method does if not overridden</text>
<text class="s m" x="16" y="332">__new__ swaps in an OOT class from op_registry_oot</text>
</svg>
<figcaption>The choice is made once, when the layer is built. Under Inductor most ops are off, so the native PyTorch code goes into the graph and gets fused.</figcaption>
</figure>

`PluggableLayer` lets an OOT plugin replace a whole layer class.

### 15. C++ ops through torch.ops

`csrc/torch_bindings.cpp` defines op schemas in the `_C` library with `STABLE_TORCH_LIBRARY_FRAGMENT`. An example schema is `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()`. `Tensor!` means the op writes into that argument. `STABLE_TORCH_LIBRARY_IMPL` binds the CUDA or CPU kernel. `REGISTER_EXTENSION` in `csrc/core/registration.h` makes the shared object importable from Python. Other libraries are `_C_cache_ops`, `_C_cuda_utils`, `_C_custom_ar` and `_moe_C`.

Python loads the shared objects through `current_platform.import_kernels()`. `_custom_ops.py` calls it at import. CUDA imports `vllm._C_stable_libtorch` and `vllm._moe_C_stable_libtorch`. ROCm imports `vllm._moe_C_stable_libtorch` and `vllm._rocm_C`. The base class imports `vllm._C` (the CPU build).

`_custom_ops.py` gives thin Python wrappers, for example `torch.ops._C.rms_norm(out, input, weight, eps)`. It also registers fake kernels with `register_fake("_C::...")`. A fake kernel computes only output shapes and dtypes. Dynamo and Inductor need it to trace through the op. Each registration is guarded by `hasattr(torch.ops._C, ...)`, so a build without the op still imports.

### 16. Build

`setup.py` picks `VLLM_TARGET_DEVICE`. It tries ROCm, then XPU, then CUDA, then CPU. macOS uses CPU. `cmake_build_ext` runs CMake configure with `-DVLLM_TARGET_DEVICE=...`. Then it runs `cmake --build --target <ext>` and `cmake --install --component <ext>` per extension. `MAX_JOBS` and `NVCC_THREADS` control parallelism. `VLLM_USE_PRECOMPILED` uses `precompiled_build_ext`, which downloads prebuilt binaries in place of a build.

`ext_modules` depends on the device. CUDA builds `_C_stable_libtorch`, `_moe_C_stable_libtorch`, `cumem_allocator`, the vendored flash attention libraries (`_vllm_fa2_C`, `_vllm_fa3_C`, `_vllm_fa4_cutedsl_C`), FlashMLA, DeepGEMM and others. Some depend on the nvcc version. ROCm builds `_rocm_C`. CPU builds `_C` plus ISA variants (`_C_AVX512`, `_C_AVX2` on x86; `_C_SVE256`, `_C_SVE128` on aarch64).

`CMakeLists.txt` sends non-CUDA, non-ROCm devices to `cmake/cpu_extension.cmake`. External kernel projects come in through `cmake/external_projects/*.cmake` with FetchContent.

### 17. Compile cache

The cache has three layers.

| Layer | Location | Content |
|---|---|---|
| AOT artifact | `VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile/<hash>/rank_<r>_<dp>/model` | The whole compiled function. Loaded with `torch.compiler.load_compiled_function`. Saved atomically with a temp file and `os.replace`. |
| vLLM compile cache | `VLLM_CACHE_ROOT/torch_compile_cache/<hash[:10]>/rank_<r>_<dp>/<prefix>/` | `cache_key_factors.json`, `computation_graph.py`, `vllm_compile_cache.py` (maps `(range, graph_index, compiler_name)` to a compiled graph handle), `transformed_code.py`. |
| Inductor and Triton caches | `inductor_cache/` and `triton_cache/` in the same dir | Set through `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR`. |

A change in any traced source file, relevant env var, config factor or pass source changes the hash. `VLLM_DISABLE_COMPILE_CACHE=1` turns the cache off. `_verify_source_unchanged` checks the AOT artifact against the current source.

## Key data structures

### CompilationConfig (selected fields)

| Field | Meaning |
|---|---|
| `mode` | `CompilationMode`: `NONE`, `STOCK_TORCH_COMPILE`, `DYNAMO_TRACE_ONCE`, `VLLM_COMPILE`. |
| `backend` | `""` (platform default), `"inductor"` or `"eager"` for `VLLM_COMPILE`. |
| `custom_ops` | List like `["none", "+rms_norm"]`. |
| `splitting_ops` | Ops where the graph is cut. Defaults to the attention ops. |
| `use_inductor_graph_partition` | Let Inductor split, not Dynamo. |
| `cudagraph_mode` | `CUDAGraphMode` value. |
| `compile_sizes`, `compile_ranges_endpoints` | What Inductor compiles for. |
| `pass_config` | `PassConfig` with fusion flags. |
| `dynamic_shapes_config` | `DynamicShapesConfig` (`type`, `evaluate_guards`, 32-bit indexing). |
| `cache_dir`, `local_cache_dir` | Compile cache paths. |
| `traced_files`, `compilation_time` | Filled at run time. |

### Runtime descriptors and entries

| Structure | File | Fields |
|---|---|---|
| `BatchDescriptor` | `forward_context.py` | `num_tokens`, `num_reqs`, `uniform`, `num_active_loras`. Frozen dataclass. Key for `CUDAGraphWrapper`. |
| `BatchExecutionDescriptor` | `v1/worker/gpu/cudagraph_utils.py` | `cg_mode`, `num_tokens`, `num_reqs`, `uniform_token_count`, `max_query_len`, `num_active_loras`, `num_ubatches`. Key for `CudaGraphManager`. |
| `ForwardContext` | `forward_context.py` | `no_compile_layers`, `attn_metadata`, `slot_mapping`, `dp_metadata`, `cudagraph_runtime_mode`, `batch_descriptor`, `ubatch_slices`, `is_padding`, `skip_compiled`, `all_moe_layers`, `moe_layer_index`, `additional_kwargs`. |
| `CUDAGraphEntry` | `compilation/cuda_graph.py` | `batch_descriptor`, `cudagraph` (a `torch.cuda.CUDAGraph`), `output` (weak reference), `input_addresses` (debug check). |
| `CUDAGraphOptions` | `compilation/cuda_graph.py` | `debug_log_enable`, `gc_disable`, `weak_ref_output`. |
| `SplitItem` | `compilation/backends.py` | `submod_name`, `graph_id`, `is_splitting_graph`, `graph`. |
| `RangeEntry` | `compilation/piecewise_backend.py` | `compile_range`, `compiled`, `runnable`. |

### Platform members (selected)

| Member | Use |
|---|---|
| `_enum`, `device_name`, `device_type`, `dispatch_key`, `dist_backend` | Identity and torch device. |
| `simple_compile_backend` | Backend for small compiles, default `"inductor"`. |
| `pass_key`, `get_pass_manager_cls` | Where and which post-grad pass manager. |
| `get_compile_backend` | Default `backend` when `""`. |
| `get_static_graph_wrapper_cls` | Graph wrapper class path. CUDA, ROCm and XPU return `vllm.compilation.cuda_graph.CUDAGraphWrapper`. |
| `get_global_graph_pool` | Shared graph memory pool. |
| `get_cudagraph_capture_defaults`, `get_*_cudagraph_capture_grid` | Capture sizes. |
| `support_static_graph_mode` | Whether graphs are possible. |
| `import_kernels`, `import_ir_kernels`, `register_triton_kernel_overrides` | Load native and IR kernels. |
| `get_attn_backend_cls` | Attention backend choice. |
| `check_and_update_config`, `apply_config_platform_defaults` | Adjust config for the device. |
| `set_additional_forward_context`, `get_default_ir_op_priority` | Device hooks. |

### Optimization levels

| Level | Mode | cudagraph_mode | Fusions |
|---|---|---|---|
| O0 | `NONE` | `NONE` | All off. |
| O1 | `VLLM_COMPILE` | `PIECEWISE` | Norm + quant, activation + quant, activation padding, MLA dual RMSNorm (when they apply). |
| O2 (default) | `VLLM_COMPILE` | `FULL_AND_PIECEWISE` | O1 plus all-reduce + RMSNorm, RoPE + KV cache fusions. |
| O3 | Same as O2 | Same as O2 | Same as O2. |

## Pseudocode

### support_torch_compile `__call__`

```python
def __call__(self, *args, **kwargs):
    if self.do_not_compile or torch.compiler.is_compiling():
        return self.forward(*args, **kwargs)
    if forward_context_available() and get_forward_context().skip_compiled:
        return self.forward(*args, **kwargs)
    if self.aot_compiled_fn is None and aot_enabled():
        self.aot_compiled_fn = try_load_aot(self, aot_path)   # may be None
    if self.aot_compiled_fn is not None:
        return self.aot_compiled_fn(self, *args, **kwargs)
    if self.compiled:
        return TorchCompileWithNoGuardsWrapper.__call__(self, *args, **kwargs)

    # first call: trace once with a dynamic token dimension
    for arg, dims in self.dynamic_arg_dims(args, kwargs):
        torch._dynamo.mark_dynamic(arg, dims)      # or mark_unbacked
    if get_forward_context().is_padding is not None:
        torch._dynamo.mark_dynamic(get_forward_context().is_padding, 0)
    with record_traced_files(self.compilation_config.traced_files):
        if aot_enabled():
            self.aot_compiled_fn = self.aot_compile(*args, **kwargs)
            self.save_aot_compiled_function()
            out = self.aot_compiled_fn(self, *args, **kwargs)
        else:
            # torch.compile(fullgraph=True, backend=VllmBackend), guards skipped
            out = TorchCompileWithNoGuardsWrapper.__call__(self, *args, **kwargs)
    self.compiled = True
    return out
```

### split_graph

```python
def split_graph(gm, splitting_ops):
    decompose_size_nodes(gm)
    subgraph_id, node_to_id, split_ids = 0, {}, []
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op == "call_function" and node.target is operator.getitem:
            node_to_id[node] = node_to_id[node.args[0]]   # stay with producer
            continue
        if should_split(node, splitting_ops):
            if not prev_was_split:
                subgraph_id += 1                           # new piece for the op
            node_to_id[node] = subgraph_id
            split_ids.append(subgraph_id)
            prev_was_split = True
        else:
            if prev_was_split:
                subgraph_id += 1                           # new piece after the op
            node_to_id[node] = subgraph_id
            prev_was_split = False
    merge_empty_only_subgraphs(gm, node_to_id)
    split_gm = split_module(gm, None, lambda n: node_to_id[n],
                            keep_original_order=True)
    return split_gm, [SplitItem(name, gid, gid in split_ids, sub)
                      for name, gid, sub in submodules(split_gm)]
```

### PiecewiseBackend: pick the compiled callable by range

```python
class PiecewiseBackend:
    def __init__(self, graph, compile_ranges, compile_sizes, sym_shape_indices):
        self.entries = {}
        for size in compile_sizes:                 # exact sizes take priority
            self.entries[Range(size, size)] = None
        for r in compile_ranges:
            self.entries[r] = None
        self.sym_shape_indices = sym_shape_indices
        self.compile_all_ranges()                  # or load_all_ranges() from cache

    def compile_all_ranges(self):
        for r in self.entries:
            with pass_context(r):                  # passes see the range
                args = concrete_args(r) if r.is_single_size() else symbolic_args()
                self.entries[r] = compiler_manager.compile(self.graph, args, r)

    def __call__(self, *args):
        n = args[self.sym_shape_indices[0]]        # runtime token count
        r = find_compile_range(self.entries, n)    # exact size, else covering range
        return self.entries[r](*args)
```

### CUDA graph capture and replay with padding

```python
# ---- piece level: vllm/compilation/cuda_graph.py ----
class CUDAGraphWrapper:
    def __call__(self, *args):
        ctx = get_forward_context()
        if ctx is None or ctx.cudagraph_runtime_mode != self.runtime_mode:
            return self.runnable(*args)            # eager, or another level owns it
        key = ctx.batch_descriptor                 # padded num_tokens, loras, ...
        entry = self.entries.get(key)
        if entry is None:                          # capture once per key
            graph = torch.cuda.CUDAGraph()
            with capture_pool(self.graph_pool), torch.cuda.graph(graph, self.graph_pool):
                out = self.runnable(*args)         # args are static buffer slices
            self.entries[key] = Entry(graph, weak_ref_tensors(out))
            return out
        entry.graph.replay()                       # inputs already in static buffers
        return entry.output

# ---- runner level: vllm/v1/worker/gpu ----
def execute(num_tokens, num_reqs, batch):
    desc = cudagraph_manager.dispatch(num_tokens, num_reqs, uniform=batch.uniform)
    n_pad = max(num_tokens, desc.num_tokens)       # smallest captured size >= real
    bufs.input_ids[:num_tokens].copy_(batch.input_ids)
    bufs.positions[:num_tokens].copy_(batch.positions)
    bufs.is_padding[:num_tokens].fill_(False)
    bufs.is_padding[num_tokens:n_pad].fill_(True)  # extra rows are dummy work
    if desc.cg_mode == FULL:
        return cudagraph_manager.run_fullgraph(desc)[:num_tokens]  # replay, slice
    bd = BatchDescriptor(num_tokens=n_pad, num_active_loras=desc.num_active_loras)
    with set_forward_context(attn_metadata, cudagraph_runtime_mode=desc.cg_mode,
                             batch_descriptor=bd, is_padding=bufs.is_padding[:n_pad]):
        hidden = model(input_ids=bufs.input_ids[:n_pad],
                       positions=bufs.positions[:n_pad])  # PIECEWISE: pieces replay
    return hidden[:num_tokens]
```

### CustomOp dispatch

```python
class CustomOp(nn.Module):
    def __new__(cls, *args, **kwargs):
        oot_cls = op_registry_oot.get(cls.name)
        return super().__new__(oot_cls or cls)

    def __init__(self):
        super().__init__()
        self._forward_method = self.dispatch_forward()

    def forward(self, *args, **kwargs):
        return self._forward_method(*args, **kwargs)

    def dispatch_forward(self):
        if not self.enabled():             # custom_ops "none" or "-name"
            return maybe_compile(self.forward_native)
        p = current_platform
        if p.is_rocm():   return self.forward_hip      # defaults to forward_cuda
        if p.is_cpu():    return self.forward_cpu
        if p.is_tpu():    return self.forward_tpu
        if p.is_xpu():    return self.forward_xpu
        if p.is_out_of_tree(): return self.forward_oot
        return self.forward_cuda
```

### Platform detection

```python
def resolve_current_platform_cls_qualname():
    if explicit_cpu_target():
        return "vllm.platforms.cpu.CpuPlatform"
    oot = {}
    for name, fn in load_plugins_by_group("vllm.platform_plugins").items():
        qualname = fn()                    # None when its hardware is absent
        if qualname is not None:
            oot[name] = qualname
    if len(oot) > 1:
        raise RuntimeError("only one platform plugin can be activated")
    if len(oot) == 1:
        return next(iter(oot.values()))
    builtin = {}
    for name, fn in builtin_platform_plugins.items():  # tpu, cuda, rocm, xpu, cpu
        qualname = fn()
        if qualname is not None:
            builtin[name] = qualname
    if len(builtin) == 1:
        return next(iter(builtin.values()))
    return "vllm.platforms.interface.UnspecifiedPlatform"

def __getattr__(name):                     # module-level, makes it lazy
    if name == "current_platform":
        global _current_platform
        if _current_platform is None:
            _current_platform = resolve_obj_by_qualname(
                resolve_current_platform_cls_qualname())()
        return _current_platform
```

### A minimal out-of-tree platform plugin

```python
# my_vllm_plugin/platform.py
from vllm.platforms.interface import Platform, PlatformEnum

class MyPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "mydev"
    device_type = "mydev"            # torch.mydev must exist
    dispatch_key = "PrivateUse1"
    dist_backend = "mydev_ccl"

    @classmethod
    def get_attn_backend_cls(cls, *args, **kwargs):
        return "my_vllm_plugin.attention.MyAttentionBackend"
    @classmethod
    def get_compile_backend(cls):
        return "inductor"
    @classmethod
    def get_static_graph_wrapper_cls(cls):
        return "my_vllm_plugin.graph.MyGraphWrapper"   # follows AbstractStaticGraphWrapper
    @classmethod
    def import_kernels(cls):
        import my_vllm_plugin._C  # noqa: F401           # registers torch.ops kernels

# my_vllm_plugin/__init__.py
def register():
    return "my_vllm_plugin.platform.MyPlatform" if mydev_present() else None

# pyproject.toml:
# [project.entry-points."vllm.platform_plugins"]
# mydev = "my_vllm_plugin:register"

# device kernel for one layer
from vllm.model_executor.custom_op import CustomOp
@CustomOp.register_oot(name="RMSNorm")
class MyRMSNorm(RMSNorm):
    def forward_oot(self, x, residual=None):
        return my_kernels.rms_norm(x, self.weight, self.variance_epsilon, residual)
```

The exact signature of the hooks in this example is simplified. Read `vllm/platforms/interface.py` for the real arguments.

## Knobs

### CompilationConfig and VllmConfig

| Knob | Effect |
|---|---|
| `-O0`..`-O3` (`optimization_level`) | Sets mode, graph mode and fusion defaults. Default O2. |
| `mode` | `CompilationMode`. |
| `backend` | `""`, `"inductor"`, `"eager"`. |
| `custom_ops` | Turn `CustomOp` kernels on or off per op. |
| `splitting_ops` | Where piecewise graphs are cut. |
| `use_inductor_graph_partition` | Inductor splits the graph. |
| `cudagraph_mode` | `NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, `FULL_AND_PIECEWISE`. |
| `prefill_cudagraph_capture_token_sizes`, `max_prefill_cudagraph_capture_tokens` | Capture sizes for mixed batches. |
| `decode_cudagraph_capture_request_sizes`, `max_decode_cudagraph_capture_requests`, `max_decode_cudagraph_capture_tokens` | Capture sizes for decode. |
| `cudagraph_capture_sizes`, `max_cudagraph_capture_size` | Older size knobs, deprecated with model runner V2. |
| `cudagraph_num_of_warmups` | Eager runs before capture. |
| `use_breakable_cudagraph` | One graph with eager attention breaks. |
| `compile_sizes`, `compile_ranges_endpoints` | Inductor compile targets. |
| `inductor_compile_config`, `inductor_passes` | Extra Inductor options and passes. |
| `pass_config.*` | `fuse_norm_quant`, `fuse_act_quant`, `fuse_attn_quant`, `fuse_allreduce_rms`, `fuse_rope_kvcache`, `fuse_qk_norm_rope_kvcache`, `fuse_rope_kvcache_cat_mla`, `enable_qk_norm_rope_fusion`, `fuse_act_padding`, `fuse_mla_dual_rms_norm`, `eliminate_noops`, `rope_kvcache_fusion_max_token_num`, `fi_allreduce_fusion_max_size_mb`. |
| `dynamic_shapes_config` | `type` (`BACKED`, `UNBACKED`, `BACKED_SIZE_OBLIVIOUS`), `evaluate_guards`. |
| `cache_dir`, `compile_cache_save_format`, `debug_dump_path` | Cache and debug output. |

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `VLLM_CACHE_ROOT` | `~/.cache/vllm` style default | Root of the compile cache. |
| `VLLM_DISABLE_COMPILE_CACHE` | `0` | Turn the compile cache off. Also turns AOT off by default. |
| `VLLM_USE_AOT_COMPILE` | `1` if cache on | Save and load whole AOT artifacts. |
| `VLLM_FORCE_AOT_LOAD` | `0` | Fail hard if the AOT load fails. |
| `VLLM_USE_MEGA_AOT_ARTIFACT` | follows AOT | Load from one standalone artifact without re-splitting. |
| `VLLM_USE_STANDALONE_COMPILE` | `1` | Use Inductor standalone compile. |
| `VLLM_USE_BYTECODE_HOOK` | `1` | Swap in compiled bytecode directly. |
| `VLLM_COMPILE_CACHE_SAVE_FORMAT` | `binary` | `binary` or `unpacked`. |
| `VLLM_COMPILE_ON_ONE_RANK` | `0` | Device-index-independent cache (torch 2.14+). |
| `VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE` | `1` | Max autotune for single-size compiles. |
| `VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING` | `1` | Coordinate descent tuning for single sizes. |
| `VLLM_DEBUG_DUMP_PATH` | unset | Dump FX graphs. Overrides `debug_dump_path`. |
| `VLLM_PATTERN_MATCH_DEBUG` | unset | Debug a fusion pattern at one FX node name. |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `0` | Turn on breakable CUDA graphs. |
| `VLLM_MOE_SKIP_PADDING` | `1` | Fill `is_padding` so MoE can skip padded rows. |
| `VLLM_PLUGINS` | unset (all) | Comma list of plugins to load. |
| `VLLM_TARGET_DEVICE` | `cuda` | Build and run target device. |
| `VLLM_TRITON_FORCE_FIRST_CONFIG` | `0` | Skip Triton autotune, use the first config. |
| `VLLM_TRITON_USE_TD` | unset (auto) | Triton tensor descriptors (auto on for XPU). |
| `MAX_JOBS`, `NVCC_THREADS` | build | Build parallelism. |
| `VLLM_USE_PRECOMPILED` | build | Use prebuilt binaries. |

## How it connects

```mermaid
sequenceDiagram
    accTitle: How it connects
    accDescr: Sequence: "dispatch num_tokens num_reqs"; "BatchExecutionDescriptor padded size and mode"; "copy inputs into static buffers, mark is_padding"; "run_fullgraph desc"; "hidden states ...
    participant Runner as "GPU model runner V2"
    participant Mgr as "CudaGraphManager"
    participant Ctx as "Forward context"
    participant Model as "Compiled model"
    participant Wrap as "CUDAGraphWrapper per piece"
    participant Attn as "Attention op eager"
    Runner->>Mgr: "dispatch num_tokens num_reqs"
    Mgr-->>Runner: "BatchExecutionDescriptor padded size and mode"
    Runner->>Runner: "copy inputs into static buffers, mark is_padding"
    alt "mode FULL"
        Runner->>Mgr: "run_fullgraph desc"
        Mgr-->>Runner: "hidden states sliced to num_tokens"
    else "mode PIECEWISE"
        Runner->>Ctx: "set_forward_context mode and BatchDescriptor"
        Runner->>Model: "forward on padded slices"
        Model->>Wrap: "piece 0"
        Wrap-->>Model: "replay graph"
        Model->>Attn: "attention with metadata from context"
        Attn-->>Model: "output buffer"
        Model->>Wrap: "piece 1"
        Wrap-->>Model: "replay graph"
        Model-->>Runner: "hidden states"
    end
```

- **Model runner (section on workers).** The V2 runner owns persistent input buffers, padding and `CudaGraphManager`. It calls `set_forward_context` for each step.
- **Attention backends.** They report `AttentionCGSupport`. This decides the final `cudagraph_mode`. Their ops are the default splitting ops. They read metadata from the forward context.
- **Model code.** Models use `@support_torch_compile` on the backbone. Layers such as `RMSNorm`, activations and rotary embedding are `CustomOp` subclasses or vLLM IR ops.
- **Quantization.** Quant kernels come from `csrc/quantization/` through `_custom_ops.py`. Fusion passes merge norm or activation with quant.
- **Distributed.** The all-reduce + RMSNorm fusion and the DP graph sync (`dispatch_cg_and_sync_dp`) touch the distributed layer. `capture_pool` sets the NCCL graph pool id.
- **Sleep mode.** With `use_cumem_cudagraph_pool`, graphs use the cuMem pool, so their memory can be released.
- **Speculative decoding.** Draft heads compile under their own model tag (for example `eagle_head`). The speculator can change the compile range end.
- **Engine startup.** Compile, warmup and graph capture all run before serving. `monitor_profiling_run` asserts that serving never triggers a compile.

## Not confirmed

- ROCm `import_kernels` does not import `_C_stable_libtorch`, but ROCm code calls `torch.ops._C` ops. How `_C` is loaded on ROCm is (not confirmed).
- The exact capture-size limits per GPU family come from config docstrings. I did not trace the resolver code in `vllm/config/vllm.py` (not confirmed).
- The internals of the external `tpu_inference` package are not in this repo (not confirmed).
- The `split_graph` pseudocode is simplified. The real merge rules for empty subgraphs and `getitem` nodes have more cases (not confirmed in detail).
- Hook signatures in the plugin example are simplified (not confirmed).
- `docs/design/fusions.md` and `docs/design/custom_op.md` were only skimmed. Claims here come from `pass_manager.py` and `custom_op.py`.
- Docs that differ from code: `docs/design/cuda_graphs.md` shows `BatchDescriptor` as a 3-field NamedTuple; the code has a frozen dataclass with `num_active_loras`. The docs mention `CudagraphDispatcher`; model runner V2 uses `CudaGraphManager`. Under model runner V2, FULL graphs are captured by `CudaGraphManager` directly, not by an outer FULL `CUDAGraphWrapper`.
