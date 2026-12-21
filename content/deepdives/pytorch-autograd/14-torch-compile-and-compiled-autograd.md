# 14. torch.compile and compiled autograd

> Scope: `torch/csrc/autograd/engine.cpp` (`Engine::execute`, `set_compiled_autograd`), `engine.h`, `node.h` (`compiled_args`, `apply_with_saved`), `torch/csrc/dynamo/compiled_autograd.h`, `torch/csrc/dynamo/python_compiled_autograd.cpp`, `torch/_dynamo/compiled_autograd.py`, `torch/_dynamo/eval_frame.py`, `torch/_dynamo/output_graph.py`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    USER["train step: pred = model(x); loss.backward()"] --> DYN["Dynamo: trace the forward bytecode"]
    DYN --> FX["FX graph + guards"]
    FX --> AOT["AOTAutograd (section 12)"]
    AOT --> IND["Inductor backend"]
    IND --> CFW["compiled forward"]
    CFW --> LOSS["loss tensor with grad_fn"]
    LOSS --> BW["loss.backward() -> Engine::execute"]
    BW --> CHK{"the_compiled_autograd set?"}
    CHK -->|"no"| EAGER["eager thread_main / evaluate_function"]
    CHK -->|"yes"| PY["python compiled autograd entry"]
    PY["compiled_autograd(graph_root, graph_task, accumulate_grad, outputs)"] --> CAP["AutogradCompilerInstance.begin_capture"]
    CAP --> NODES["for each Node: compiled_args(...) then apply_with_saved(...)"]
    NODES --> GRAPH["FX graph of the backward"]
    GRAPH --> REORDER["reorder hook / AccumulateGrad nodes, DCE"]
    REORDER --> CMP["compiler_fn: torch.compile of the backward graph"]
    CMP --> RUN["runtime_wrapper executes compiled backward"]
    RUN --> CACHE[("compiled autograd cache: CacheKey per node")]
    CACHE --> RUN
```

`torch.compile` compiles the forward and the backward that autograd would build. Compiled autograd goes one step further: it captures the backward *itself* as a graph and compiles it, so even the engine's node traversal is replaced by compiled code.

## What this part does

Two related systems:

1. **`torch.compile`**: Dynamo traces Python bytecode into an FX graph with guards, AOTAutograd turns it into forward and backward graphs, and a backend such as Inductor compiles them. From the autograd point of view, the interesting part is that the compiled forward still produces a normal `grad_fn`, so `loss.backward()` works unchanged.

2. **Compiled autograd**: when enabled, `Engine::execute` does not walk the graph node by node. It hands the whole backward graph to a Python compiler, which traces every node into one FX graph, compiles it with `torch.compile`, caches it keyed by a per-node `CacheKey`, and runs the compiled function. This removes Python and C++ per-node overhead from the backward and lets the backward be fused like a forward.

The user-facing switch is `torch._dynamo.config.compiled_autograd = True`, or the `_enable` context manager.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/engine.cpp` | `Engine::execute` checks `the_compiled_autograd` and calls it instead of running the queue |
| `torch/csrc/autograd/engine.h` | `compiled_autograd_fn` typedef, `set_compiled_autograd` |
| `torch/csrc/autograd/node.h` | Virtual `compiled_args(CompiledNodeArgs&)`, `apply_with_saved(variable_list, SwapSavedVariables&)`, `is_aot_backward()` |
| `torch/csrc/dynamo/compiled_autograd.h` | `CompiledNodeArgs`, `SwapSavedVariables`, `CacheKey`, `NodeCall`, `TensorArgs`, `IValuePacker`, `PyCompilerInterface` |
| `torch/csrc/dynamo/python_compiled_autograd.cpp` | The Python-facing C++ entry: capture loop and `PyCompilerInterface` implementation |
| `torch/_dynamo/compiled_autograd.py` | `AutogradCompilerInstance`: traces the graph, reorders nodes, compiles and caches |
| `torch/_dynamo/eval_frame.py` | Dynamo's frame evaluation entry and `torch.compile` |
| `torch/_dynamo/output_graph.py` | Graph building, guards, and the handoff to AOTAutograd |
| `torch/_dynamo/config.py` | `compiled_autograd`, `compiled_autograd_verbose`, cache and fallback knobs |

## How it works, step by step

### torch.compile, briefly

`torch.compile(model)` installs a Dynamo frame-evaluation hook. On the first call:

1. Dynamo traces the Python bytecode of `forward` into an FX graph, recording guards on shapes, dtypes, globals and types.
2. `output_graph.py` hands the graph to AOTAutograd, which does the metadata pass and the joint capture from section 12.
3. The backend (Inductor by default) compiles the forward and backward graphs into fused kernels.
4. A cache entry stores the compiled callables plus the guards.

Later calls with the same guards reuse the entry. If a guard fails, Dynamo re-traces, possibly producing a new graph. The result of the compiled forward is an ordinary tensor with a `grad_fn`, because `AOTDispatchAutograd` is a real `autograd.Function` (section 12). That is why the rest of the autograd stack does not need to know that compilation happened.

### The compiled-autograd hook in the engine

`Engine::execute` runs the usual setup (`init_local_ready_queue`, `GraphTask` creation, `compute_dependencies`) and then checks a global atomic function pointer:

```cpp
std::atomic<Engine::compiled_autograd_fn> the_compiled_autograd = nullptr;
...
auto compiled_autograd = the_compiled_autograd.load();
if (compiled_autograd != nullptr) {
  // reentrancy and accumulation checks
  return (*compiled_autograd)(graph_root, *graph_task, accumulate_grad, outputs);
}
```

The indirection exists because the compiled-autograd code lives in a different shared object that needs Python symbols (`engine.h` says so). `set_compiled_autograd` installs the pointer and refuses to run from multiple Python threads at once.

Two limitations are enforced here: reentrant compiled autograd (a compiled backward that triggers another backward) is not supported, and `disallow_implicit_grad_accumulation=True` is rejected. Both are explicit `TORCH_CHECK_NOT_IMPLEMENTED` errors rather than silent misbehavior.

### The node contract

Compiled autograd needs from every `Node` two things that eager execution never needs:

```cpp
// 1) Extract tensors/symint args and collect node info for specialization.
virtual void compiled_args(CompiledNodeArgs& args) const;

// 2) Call apply() with different saved tensors.
virtual variable_list apply_with_saved(
    const variable_list& inputs, SwapSavedVariables& saved);
```

`compiled_args` reports every argument that the node will use, so the compiler can decide what is a graph input (tensors, symints) and what is a constant to specialize on (dtypes, devices, scalars). `apply_with_saved` is `apply` with a swap layer: `saved.before(x)` replaces a saved tensor by its proxy, `apply()` runs the real backward math on proxies, `saved.after(x)` restores it.

`is_aot_backward()` marks the `AOTBackward` node that `torch.compile` produces, so compiled autograd can treat it specially (it inlines the AOT backward graph instead of re-tracing an opaque call).

Every generated `FooBackward` class implements both methods, which is why section 03's code generation matters here too.

### Capture

`_enable(compiler_fn, dynamic)` calls `torch._C._dynamo.compiled_autograd.set_autograd_compiler(functools.partial(AutogradCompilerInstance, compiler_fn), dynamic)` and disables autograd multithreading for the duration. The C++ side, on the next backward, calls into `AutogradCompilerInstance`:

`begin_capture(inputs, sizes, scalars, origins, accumulate_grad, check_nans)`:

- creates a `ShapeEnv`, a `FakeTensorMode`, a `PythonKeyTracer` and a `ProxyTorchDispatchMode`;
- turns the real input tensors into fake tensors, and sizes and scalars into symints and proxy scalars;
- creates graph placeholders: `inputs`, `sizes`, `scalars`, `hooks`, `packed_data`;
- sets up a `NaNChecker` if requested.

Then for each node in the backward graph, in order, the compiler calls `compiled_args` and `apply_with_saved`. The tensor/symint arguments become references to the placeholders (via `TensorArgs`, `LiftedIValueArg`, and `IValuePacker`), and the constants are folded into a `CacheKey`. If the key matches a cached entry, the node's tracing is skipped and the cached subgraph is reused.

```mermaid
sequenceDiagram
    participant CA as AutogradCompilerInstance
    participant N as Node
    participant AR as CompiledNodeArgs
    participant SV as SwapSavedVariables
    participant K as CacheKey
    participant G as FX graph
    CA->>N: compiled_args(AR)
    N->>AR: collect(tensor), collect(symint), collect(dtype), collect(device), ...
    AR->>CA: tensors/symints -> TensorArgs / LiftedIValueArg
    AR->>K: constants concatenated (type_index + bytes)
    alt CacheKey hit
        CA->>G: reuse cached subgraph
    else CacheKey miss
        CA->>N: apply_with_saved(inputs, SV)
        N->>SV: before(saved_tensor), before(symint)
        N->>G: apply() traced by ProxyTorchDispatchMode
        N->>SV: after(saved_tensor), after(symint)
        CA->>K: store key -> subgraph
    end
```

`SavedVariable::unpack` interacts with this: when a saved tensor has an unpack hook, `CompiledNodeArgs::collect(const SavedVariable&, bool is_output)` moves the hook and packed input into the graph (`call_unpack`) instead of unpacking eagerly. This preserves `saved_tensors_hooks` semantics under compilation.

`AutogradCompilerInstance` has special paths for `CopySlices` (`copy_slices_prologue` / `copy_slices_epilogue` reimplement part of `CopySlices::apply` in Python), for `AOTBackward` (`proxy_call_aot_backward` copies the AOT backward graph in), and for hooks (`proxy_call_hook`, `tensor_pre_hook`, `pre_hook`, `post_hook`, `post_acc_grad_hook`).

### From graph to runtime

`end_capture` finishes the FX graph:

- appends a final-callbacks stub and the output node;
- deletes dummy tensor metadata;
- reorders nodes to mimic eager scheduling: unpack-hook nodes are delayed, tensor pre-hooks and pre-hooks are scheduled as early as possible, `AccumulateGrad` nodes are reordered, post-accumulate and post-hooks follow;
- runs DCE and drops unused size inputs;
- builds a `GraphModule`;
- compiles it through `compiler_fn` (typically `torch.compile`) and returns a `runtime_wrapper` that executes the compiled backward with the real inputs, sizes, scalars, hooks and packed data.

The graph is cached, keyed by the `CacheKey` sequence. A second iteration with the same shapes and node types reuses the compiled backward.

### What stays eager

- `AccumulateGrad` still has to write into `.grad`; it becomes a node in the graph, not a vanished step.
- Post-accumulate hooks and tensor hooks are scheduled as explicit nodes.
- If a node cannot be traced, the compiler can fall back to running it eagerly. `compiled_autograd_enabled_force_eager` handles the case where the user set Dynamo's stance to `force_eager`.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `compiled_autograd_fn` | `engine.h` | function pointer signature | Layer between engine and the Python-enabled .so |
| `CompiledNodeArgs` | `compiled_autograd.h` | reference to `AutogradCompilerCall` and `NodeCall` | Collects a node's args and constants |
| `SwapSavedVariables` | `compiled_autograd.h` | stashed tensors, variables, symints, ivalues | Proxy swap during tracing |
| `CacheKey` | `compiled_autograd.h` | `std::type_index`, bytes, length | Specialization key per node |
| `NodeCall` / `NodeCalls` | `compiled_autograd.h` | node id and `Node` pointer | Identity of a node within one capture |
| `TensorArg` / `TensorArgs` | `compiled_autograd.h` | input index, proxy tensor | Lifts tensors to graph inputs |
| `IValuePacker<T>` | `compiled_autograd.h` | `pack` / `unpack` | Serializes constants into the key |
| `AutogradCompilerInstance` | `_dynamo/compiled_autograd.py` | tracer, proxy mode, shape env, stack | Python-side capture and compile |
| `PyCompilerInterface` | `compiled_autograd.h` | virtual `bind_function`, `call_function`, `call_unpack`, `call_accumulate_grad`, ... | C++ to Python callbacks |

## Pseudocode

```python
# simplified from engine.cpp and torch/_dynamo/compiled_autograd.py

def engine_execute(roots, inputs, keep_graph, create_graph, accumulate_grad, outputs):
    graph_task = GraphTask(keep_graph, create_graph, roots)
    compute_dependencies(graph_root, graph_task)
    if the_compiled_autograd is not None:
        assert not reentrant
        assert not disallow_implicit_grad_accumulation
        return the_compiled_autograd(graph_root, graph_task, accumulate_grad, outputs)
    ready = ReadyQueue(root)
    thread_main(graph_task, ready)          # eager path from section 05


def compiled_autograd(graph_root, graph_task, accumulate_grad, outputs):
    compiler = AutogradCompilerInstance(compiler_fn)
    compiler.begin_capture(inputs, sizes, scalars, origins, accumulate_grad)
    for node in topological_order(graph_root):
        key = CacheKey(type(node))
        args = CompiledNodeArgs(compiler_call, NodeCall(node))
        node.compiled_args(args)            # collects tensors/symints + constants
        if key not in cache:
            node.apply_with_saved(inputs, SwapSavedVariables(compiler))
    graph = compiler.end_capture(outputs)    # reorder, DCE, build GraphModule
    compiled_fn = torch.compile(graph)      # or the user's compiler_fn
    return compiled_fn(real_inputs, real_sizes, ...)
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `torch._dynamo.config.compiled_autograd=True` | dynamo config | Enable compiled autograd |
| `_enable(compiler_fn, dynamic=...)` | `_dynamo/compiled_autograd.py` | Context-manager form of the same |
| `compiled_autograd_verbose` | dynamo config | Log the captured graph |
| `dynamic` | `_enable` | Treat tensors in the backward graph as dynamic |
| `backward(..., accumulate_grad=...)` | `torch.autograd` | Not supported with compiled autograd when implicit accumulation is disallowed |
| `torch.compile(..., backend=...)` | `torch._dynamo` | Backend for both forward and the compiled backward |
| `fullgraph=True` | `torch.compile` | Fail instead of falling back to eager |

## How it connects

- Section 05: `Engine::execute` is the same entry, and compiled autograd replaces only its inner loop.
- Section 03: generated `FooBackward` nodes implement `compiled_args` and `apply_with_saved`.
- Section 04: saved tensors and unpack hooks become graph inputs and `call_unpack` nodes.
- Section 06: `AccumulateGrad` becomes an explicit node in the captured graph.
- Section 12: `torch.compile`'s forward and backward come from AOTAutograd; compiled autograd compiles the backward that those produce.
- Section 13: the partitioner decides what the AOT backward saves, which becomes the inputs of the compiled-autograd graph.

## Not confirmed

- I did not enable compiled autograd and inspect a captured graph; the description comes from the source and its docstrings.
- The exact node-reordering rules are summarized; each `reorder_*` function has its own rationale in comments that I did not reproduce.
- The interaction between compiled autograd and CUDAGraph trees was not traced (only the `move_graph_nodes_to_cuda` step was noted).
- The Dynamo side is described at the level needed for the autograd story; its guard and cache internals are outside this guide.
