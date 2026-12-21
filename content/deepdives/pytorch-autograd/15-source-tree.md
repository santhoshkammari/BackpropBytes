# 15. The source tree that matters

> Source: PyTorch commit 3c506be. Counts are files and lines measured with `find` and `wc` on the sparse checkout used for this guide, so they cover the folders listed here, not the whole repo.

## How to read this tree

- Each line is one folder or file. The text after `#` says what it does, in a few words.
- `→ §05` means section 05 of this guide explains that part in depth.
- `[61 h, 42 cpp, 41,748 lines]` gives checked-out file counts and their total lines.
- Some folders are huge in the real repo but not fully checked out here. They are listed at the end, marked as not read.
- Read top to bottom: the tensor core, then the C++ engine, then codegen, then the Python layers.

## Repository top level (the parts this guide uses)

```text
pytorch/  (commit 3c506be)
├── aten/src/ATen/core/            # TensorImpl and the AutogradMeta interface           → §01
├── torch/csrc/autograd/           # C++ autograd core: Variable, Node, Engine, SavedVariable, Python bindings
│   ├── functions/                # the concrete Nodes: AccumulateGrad, CopySlices, ...    → §06
│   └── utils/                    # small helpers: layout contract, hooks, warnings
├── torch/csrc/dynamo/             # compiled autograd C++: CompiledNodeArgs, SwapSavedVariables → §14
├── tools/autograd/               # derivatives.yaml and the generators                     → §03
│   └── templates/                # C++ source templates the generators fill in
├── torch/autograd/               # Python API: backward, grad, Function, grad_mode, forward_ad, profiler → §07–§10
├── torch/_functorch/             # torch.func transforms, AOTAutograd, min-cut partitioner  → §11–§13
│   └── _aot_autograd/            # the AOTAutograd pipeline
├── torch/_dynamo/                # Dynamo and the Python side of compiled autograd        → §14
└── torch/utils/checkpoint.py     # selective checkpointing tags (not in this checkout)    → §13
```

## The layers, in one picture

```mermaid
flowchart TD
    subgraph L4["User and library layer"]
        PY["torch/autograd/*.py"]
        FUNC["torch/_functorch/*.py"]
        DYN["torch/_dynamo/*.py"]
    end
    subgraph L3["Bindings"]
        PV["python_variable.cpp: THPVariable"]
        PF["python_function.cpp: THPFunction"]
        PE["python_engine.cpp: Engine bindings"]
        PDA["torch/csrc/dynamo: compiled autograd"]
    end
    subgraph L2["C++ autograd core"]
        VAR["variable.h/.cpp: AutogradMeta, Variable"]
        SAV["saved_variable.cpp, variable_info.cpp"]
        GRAPH["node.h, edge.h, function.h, graph_task.h"]
        ENG["engine.cpp, input_buffer.cpp"]
        ACC["functions/accumulate_grad.cpp"]
    end
    subgraph L1["ATen core"]
        TI["TensorImpl: optional autograd meta"]
        DISP["Dispatcher and dispatch keys"]
    end
    subgraph L0["Codegen"]
        YAML["tools/autograd/derivatives.yaml"]
        GEN["gen_variable_type.py, gen_inplace_or_view_type.py, load_derivatives.py"]
    end
    PY --> PV
    PY --> PF
    FUNC --> PF
    DYN --> PDA
    PV --> VAR
    PF --> GRAPH
    PE --> ENG
    PDA --> GRAPH
    VAR --> TI
    SAV --> VAR
    GRAPH --> ENG
    ENG --> ACC
    ACC --> VAR
    GEN --> L3
    YAML --> GEN
    DISP --> L2
```

**How to read it.** Arrows are "calls into" or "is built on". The generated `VariableType` kernels are the glue between the dispatcher (L1) and the graph (L2): they run the real op, then create the node. The Python layers only ever touch the bindings.

## torch/csrc/autograd, folder by folder

The core is 61 headers and 42 `.cpp` files: 41,748 lines.

| Area | Files | What it does | Section |
| - | - | - | - |
| `variable.h` / `variable.cpp` | 2 | `AutogradMeta`, `DifferentiableViewMeta`, `Variable`, `set_data`, view creation | §01, §02 |
| `autograd_meta.cpp` | 1 | `set_fw_grad`, `fw_grad`, forward-AD layout and view propagation | §10 |
| `edge.h`, `node.h`, `function.h`, `graph_task.h` | 4 | `Edge`, `Node`, `Function`, `GraphTask`: the graph model | §02 |
| `engine.h` / `engine.cpp` | 2 | `Engine::execute`, `compute_dependencies`, `thread_main`, `evaluate_function`, ready queue, compiled autograd hook | §05, §14 |
| `input_buffer.h` / `.cpp` | 2 | Sums gradients arriving on the same input slot | §05 |
| `saved_variable.h` / `.cpp`, `variable_info.h` / `.cpp` | 4 | Stored tensors for backward, version counter checks | §04 |
| `functions/accumulate_grad.h` / `.cpp` | 2 | The leaf sink that writes `.grad` | §06 |
| `functions/basic_ops.h` / `.cpp`, `tensor.h` / `.cpp`, `comm.h` / `.cpp` | 6 | `GraphRoot`, `AccumulateGrad`, `CopySlices`, `Error`, distributed nodes | §02, §06 |
| `functions/utils.h` / `.cpp`, `lambda_post_hook.h` | 3 | Shared helpers for node implementations | §06 |
| `FunctionsManual.h` / `.cpp` | 2 | Hand-written backward formulas for ops that codegen cannot express | §03 |
| `grad_mode.h`, `InferenceMode.h` | 2 | Thread-local mode state | §09 |
| `forward_grad.h` / `.cpp` | 2 | `ForwardADLevel`, `ForwardGrad` | §10 |
| `anomaly_mode.h` / `.cpp` | 2 | Anomaly detection and stack traces | §08 |
| `python_variable.h` / `.cpp` | 2 | `THPVariable`: the Python tensor object | §07 |
| `python_function.h` / `.cpp` | 2 | `THPFunction`: the Python `autograd.Function` bridge | §07 |
| `python_engine.h` / `.cpp` | 2 | Python-side `Engine` and `backward`/`grad` bindings | §05, §08 |
| `python_hook.h` / `.cpp`, `cpp_hook.h` / `.cpp` | 4 | Python and C++ hook adapters | §08 |
| `python_saved_variable_hooks.h` / `.cpp` | 2 | `saved_tensors_hooks` from Python | §04 |
| `python_anomaly_mode.h` / `.cpp` | 2 | Python stack traces in anomaly mode | §08 |
| `custom_function.h` / `.cpp` | 2 | `CppNode`, `AutogradContext`, the C++ custom Function API | §07 |
| `autograd.h` / `.cpp` | 2 | `torch::autograd::grad` and `backward` in C++ | §08 |
| `profiler*.h` / `.cpp`, `record_function_ops.h` / `.cpp` | 9 | Kineto profiler, Python profiler, record_function | §08 |
| `python_torch_functions*.cpp`, `python_variable_indexing.cpp`, `VariableTypeManual.cpp` | 6 | Manual Python bindings that codegen does not cover | §07 |
| `utils/` | 8 | Layout contract, error messages, arg parsing, warnings, output wrapping | §06 |
| `README.md` | 1 | The original design notes for the autograd system | §02 |

## tools/autograd: the codegen

12 Python files (7,835 lines) plus 6 headers and 16 C++ templates.

```mermaid
flowchart LR
    Y["derivatives.yaml: 695 entries"] --> LD["load_derivatives.py: parse, expand shorthands"]
    D["deprecated.yaml"] --> LD
    LD --> GD["FunctionMetadata / differentiable inputs"]
    GD --> GAF["gen_autograd_functions.py -> Functions.h/.cpp (one class per backward)"]
    GD --> GVT["gen_variable_type.py -> VariableType_*.cpp (per shard)"]
    GD --> GIOV["gen_inplace_or_view_type.py -> ADInplaceOrViewType.cpp"]
    GD --> GPF["gen_python_functions.py -> python_torch_functions.cpp"]
    GD --> GVF["gen_variable_factories.py, gen_view_funcs.py, gen_trace_type.py"]
    T["templates/*.cpp.in"] --> GAF
    T --> GVT
    T --> GIOV
    GAF --> OUT["build/.../generated/ (not checked in)"]
    GVT --> OUT
    GIOV --> OUT
```

- `derivatives.yaml` is the single source of truth: one entry per differentiable op, with the backward formula and optional forward-mode `result:` formula.
- `load_derivatives.py` parses it, expands `auto_element_wise`, `auto_linear`, and validates names.
- `gen_variable_type.py` emits the Autograd kernel: call the real op, wrap outputs, create the node, save tensors, handle views and in-place.
- `gen_autograd_functions.py` emits one `FooBackward` class per op into `Functions.h` / `Functions.cpp`.
- `gen_inplace_or_view_type.py` emits the `ADInplaceOrView` kernels that bump version counters and create views.
- Everything generated goes to the build directory, not the repo.

The generated file count is a build artifact. At this commit the source has 695 `derivatives.yaml` entries and the Autograd kernels are split into 10 shards (`VariableType_0.cpp` to `VariableType_9.cpp`), plus `Functions.cpp`, `ADInplaceOrViewType.cpp` and the Python function files.

## torch/autograd: the Python API

15 files, 10,829 lines.

| File | What it does | Section |
| - | - | - |
| `__init__.py` | Re-exports `backward`, `grad`, `Variable`, mode classes | §08 |
| `function.py` | `Function`, `FunctionCtx`, `once_differentiable`, `setup_context` | §07 |
| `grad_mode.py` | `no_grad`, `enable_grad`, `set_grad_enabled`, `inference_mode` | §09 |
| `forward_ad.py` | `dual_level`, `make_dual`, `unpack_dual`, `enter_dual_level` | §10 |
| `graph.py` | `node`, hooks, `save_on_cpu`, `saved_tensors_hooks` | §04, §08 |
| `anomaly_mode.py` | `detect_anomaly` | §08 |
| `functional.py` | `jacobian`, `hessian`, `vjp`, `jvp`, `vhp`, `hvp`, `functional_jacobian` | §08 |
| `gradcheck.py` | Numerical gradient checking | §08 |
| `variable.py` | `Variable` alias and the metadata accessors | §01 |
| `profiler.py`, `profiler_legacy.py`, `profiler_util.py` | Profiler front end | §08 |
| `_functions/tensor.py`, `_functions/utils.py` | Legacy helper Functions | §07 |

## torch/_functorch: transforms and AOTAutograd

59 Python files, 41,998 lines.

| File or folder | What it does | Section |
| - | - | - |
| `apis.py` | `vmap`, `grad`, `grad_and_value`, `chunk_vmap` | §11 |
| `eager_transforms.py` | `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `_autograd_grad`, nesting helpers | §11 |
| `vmap.py` | `vmap_impl`, `_flat_vmap`, chunked vmap, `restore_vmap` | §11 |
| `make_functional.py`, `functional_call.py` | Functional module API | §11 |
| `autograd_function.py` | `autograd.Function` rules under transforms | §07, §11 |
| `aot_autograd.py` | `aot_function`, `aot_module`, `aot_module_simplified` | §12 |
| `_aot_autograd/graph_compile.py` | The AOT pipeline stages | §12 |
| `_aot_autograd/graph_capture.py` | Inference capture and joint capture | §12 |
| `_aot_autograd/graph_capture_wrappers.py` | `fn_prepped_for_autograd`, `create_joint`, `create_functionalized_fn` | §12 |
| `_aot_autograd/collect_metadata_analysis.py` | The metadata pass | §12 |
| `_aot_autograd/schemas.py` | `AOTConfig`, `ViewAndMutationMeta` | §12 |
| `_aot_autograd/runtime_wrappers.py` | Runtime wrappers and `AOTDispatchAutograd` | §12 |
| `_aot_autograd/functional_utils.py` | Functionalization helpers | §12 |
| `_aot_autograd/autograd_cache.py` | The AOTAutograd cache | §12 |
| `partitioners.py` | `default_partition`, `min_cut_rematerialization_partition` | §13 |
| `predispatch.py`, `pyfunctorch.py`, `utils.py`, `config.py` | Transform plumbing and configuration | §11 |

## torch/_dynamo: Dynamo and compiled autograd

154 Python files, 153,775 lines (the whole folder is checked out).

| File or folder | What it does | Section |
| - | - | - |
| `eval_frame.py` | The frame-evaluation hook and `torch.compile` | §14 |
| `output_graph.py` | Graph building, guards, handoff to AOTAutograd | §14 |
| `compiled_autograd.py` | `AutogradCompilerInstance`: trace, reorder, compile, cache the backward | §14 |
| `config.py` | `compiled_autograd`, cache and fallback settings | §14 |
| `variables/` | Dynamo's symbolic variable tracking | §14 |
| `backends/` | Backend registry (`eager`, `aot_eager`, `inductor`, ...) | §14 |
| `convert_frame.py`, `guards.py`, `symbolic_convert.py` | The tracing machinery | §14 |

## torch/csrc/dynamo: compiled autograd, C++ side

17 headers and 11 `.cpp` files, 17,117 lines.

| File | What it does | Section |
| - | - | - |
| `compiled_autograd.h` | `CompiledNodeArgs`, `SwapSavedVariables`, `CacheKey`, `NodeCall`, `TensorArgs`, `IValuePacker`, `PyCompilerInterface` | §14 |
| `python_compiled_autograd.cpp` | The Python-facing capture loop and interface implementation | §14 |
| `init.cpp` | Module init for `torch._C._dynamo` | §14 |
| `cpython_defs.c`, `eval_frame.c`, `guards.cpp`, `cache_entry.cpp` | Dynamo's C/C++ support code | §14 |

## aten/src/ATen/core: the tensor

91 headers and 55 `.cpp` files, 42,492 lines. The autograd-relevant pieces:

| File | What it does | Section |
| - | - | - |
| `TensorImpl.h` | The tensor object: sizes, strides, storage, and an optional `AutogradMetaInterface` pointer | §01 |
| `TensorBody.h` | The `Tensor` handle and its `requires_grad`, `grad_fn`, `backward` methods | §01 |
| `dispatch/DispatchKey.h` | `Autograd`, `ADInplaceOrView`, `FuncTorch*`, `Python`, `InferenceMode` keys | §03, §09 |
| `FunctionSchema.h` | Op schemas used by codegen and custom Functions | §03, §07 |
| `boxing/` | Kernel registration and calling conventions | §03 |

## Where the generated code lives

Nothing generated is committed. At build time `tools/autograd/gen_autograd.py` writes into the build folder:

```text
build/.../torch/csrc/autograd/generated/
├── Functions.h / Functions.cpp        # one FooBackward class per differentiable op
├── VariableType_0.cpp ... _9.cpp      # the Autograd kernels, 10 shards
├── ADInplaceOrViewType.cpp            # version bumps and view creation
├── python_torch_functions.cpp        # Python bindings for torch.* ops
├── python_variable_methods.cpp       # Python bindings for tensor methods
├── python_nn_functions.cpp, python_linalg_functions.cpp, ...
├── ViewFuncs.h / ViewFuncs.cpp        # per-view backward helpers
└── TraceType.cpp                     # the tracing kernels
```

## Not in this checkout

These paths matter for the guide but were not checked out, so they are referenced from the surrounding code rather than read directly:

- `torch/utils/checkpoint.py`: `checkpoint`, `CheckpointPolicy`, `create_selective_checkpoint_contexts`. The partitioner's use of `CheckpointPolicy` was read in `partitioners.py`. → §13
- `torch/func/__init__.py`: the public re-export of `torch._functorch`. → §11
- `torch/csrc/functorch/`: the C++ interpreter for functorch transforms. → §11
- `aten/src/ATen/native/`: the real operator implementations. → §03
- `test/`: the autograd and functorch test suites.
- `torchgen/`: the ATen code generator that shares `derivatives.yaml` parsing with `tools/autograd`.

## Not confirmed

- Counts are from the sparse checkout, not the full repository. Folders not checked out are excluded from every number.
- The line counts change with every commit; they describe 3c506be.
- The generated file list is inferred from `tools/autograd`'s generators and templates, not from a build output directory, since this checkout was never built.
