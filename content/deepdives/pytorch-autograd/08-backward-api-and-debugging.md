# 08. Backward API, hooks, anomaly mode and profiler

> Scope: `torch/autograd/__init__.py`, `torch/autograd/graph.py`, `torch/csrc/autograd/python_variable.cpp`, `python_engine.cpp`, `node.h`, `engine.cpp`, `anomaly_mode.h`, `anomaly_mode.cpp`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    U["User code"] --> BW["torch.autograd.backward"]
    U --> GD["torch.autograd.grad"]
    BW --> MG["_make_grads: seed = ones or given"]
    GD --> MG
    MG --> ERB["_engine_run_backward"]
    ERB --> RB["Variable._execution_engine.run_backward"]
    RB --> ENG["Engine::execute"]
    ENG --> HOOKS["tensor pre-hooks, node pre-hooks"]
    HOOKS --> APPLY["Node.apply"]
    APPLY --> POST["node post-hooks"]
    POST --> AG["AccumulateGrad"]
    AG --> PAH["post-accumulate-grad hook"]
    ERB --> CAP["grad: captures return values"]
    ENG --> PROF["RecordFunction events"]
    ENG --> ANO["anomaly: forward traceback on error"]
```

Three user-facing layers sit on top of the engine: the two entry functions (`backward`, `grad`), the hook system, and the debugging tools (anomaly mode and the profiler).

## What this part does

Section 05 ran the engine. This part covers how users reach it and what they can attach to it.

- `torch.autograd.backward` computes gradients and accumulates them into leaf `.grad`.
- `torch.autograd.grad` computes gradients and returns them, without touching `.grad`.
- Hooks let user code run before or after a node, or after a leaf accumulates.
- Anomaly mode stores forward tracebacks and checks for NaN, so a failing backward points at the forward op that caused it.
- The profiler records backward events and correlates them with forward events.

## File map

| Path | One line |
| - | - |
| `torch/autograd/__init__.py` | `backward`, `grad`, `_make_grads`, argument handling |
| `torch/autograd/graph.py` | `_engine_run_backward`, `Node`, hook helpers, saved tensor hooks |
| `torch/csrc/autograd/python_variable.cpp` | Tensor hook registration, `backward` binding |
| `torch/csrc/autograd/python_engine.cpp` | `run_backward` binding, Python hook accessors |
| `torch/csrc/autograd/node.h` | Hook containers, `operator()`, anomaly metadata |
| `torch/csrc/autograd/engine.cpp` | Hook calls in `evaluate_function`, NaN check, exception path |
| `torch/csrc/autograd/anomaly_mode.h` | `AnomalyMode`, `DetectAnomalyGuard`, `AnomalyMetadata` |
| `torch/csrc/autograd/anomaly_mode.cpp` | Global flags and traceback printing |

## How it works, step by step

### backward versus grad

Both functions take outputs and optional seed gradients, and both call the engine. The difference is two flags:

| Flag | `backward` | `grad` |
| - | - | - |
| `accumulate_grad` | true | false |
| `inputs` / `outputs` | empty unless `inputs=` is passed | always the requested inputs |
| `allow_unreachable` | true | `allow_unused` |
| Return value | none | tuple of gradients |

`Engine::execute` asserts `accumulate_grad || !outputs.empty()`: `grad` must say which inputs it wants, `backward` can rely on leaves.

The seed gradient comes from `_make_grads`:

- If `grad_tensors` is given, each entry is checked against the matching output.
- If not, and the output is a scalar, the seed is `ones_like`.
- If not, and the output is not scalar, it raises "grad can be implicitly created only for scalar outputs".

`retain_graph` defaults to `create_graph`. This is why `backward(create_graph=True)` keeps the graph: the backward ops are part of the new graph, so the old one must stay alive.

`_engine_run_backward` adds one more piece: when logging is at DEBUG level, it registers hooks on the whole graph to log each node. Then it calls `Variable._execution_engine.run_backward(...)`, which is `PythonEngine::run_backward` in C++.

`is_grads_batched=True` wraps the engine call in `_vmap_internals._vmap`, so the user can pass a batch of seed vectors and get a batch of gradients. This is vectorized VJP, not a loop.

### How grad returns values

`grad` passes its inputs as `outputs` to the engine. `GraphTask::init_to_execute` then builds `exec_info_` with captures: for each requested input, a `Capture(input_idx, output_idx)` that copies the arriving gradient into `captured_vars_`. After the run, `future_result_` holds those captured gradients.

This is why `grad` can skip `.grad` entirely, and why `allow_unused` matters: an input that never receives a gradient has no capture, so the result is `None` unless `materialize_grads` fills it.

### The hook surface

| Hook | Registered on | Signature | Runs |
| - | - | - | - |
| Tensor pre-hook | `tensor.register_hook(fn)` | `fn(grad) -> grad or None` | Before the node that consumes the tensor |
| Retains-grad hook | `tensor.retain_grad()` | internal | After other tensor pre-hooks |
| Node pre-hook | `node.register_prehook(fn)` | `fn(grad_outputs) -> tuple or None` | Before `apply`, only if the node runs |
| Node post-hook | `node.register_hook(fn)` | `fn(grad_inputs, grad_outputs) -> tuple or None` | After `apply` |
| Post-accumulate hook | `tensor.register_post_accumulate_grad_hook(fn)` | `fn(tensor)` | After `.grad` is written on a leaf |
| Multi-grad hook | `torch.autograd.graph.register_multi_grad_hook(tensors, fn)` | `fn(grads)` | When all listed tensors have their gradient |
| Module hook | `nn.Module.register_full_backward_hook` | `fn(module, grad_input, grad_output)` | Wraps node hooks on the module's boundary |

The ordering note in `node.h` explains why there are three separate pre-hook fields:

- `pre_hooks_` run only when the node itself runs.
- `tensor_pre_hooks_` run whenever the engine traverses the node, even if it is pruned and will not run. This matters for `inputs=` and `grad`.
- `retains_grad_hooks_` run after all other tensor pre-hooks.

The engine applies them in `call_function`: tensor pre-hooks first, then node pre-hooks, then `will_release_variables`, then `apply`, then post-hooks. The post-accumulate hook is called at the end of `AccumulateGrad::apply` (section 06).

Each hook returns a `RemovableHandle`. The C++ containers are `FunctionPreHook` / `FunctionPostHook` vectors on the `Node`, and the Python implementations are `PyFunctionPreHook`, `PyFunctionPostHook`, `PyFunctionTensorPreHook` and `PyFunctionTensorPostAccGradHooks`.

```mermaid
flowchart LR
    G["grad_output arrives"] --> TP["tensor pre-hooks<br/>tensor.register_hook"]
    TP --> RG["retains-grad hooks"]
    RG --> PP["node pre-hooks<br/>only if the node runs"]
    PP --> WR["will_release_variables()"]
    WR --> AP["apply()"]
    AP --> PH["node post-hooks"]
    PH --> AG["AccumulateGrad writes .grad"]
    AG --> PA["post-accumulate-grad hook"]
```

Tensor pre-hooks run even when the node is pruned, which is why they are a separate list from node pre-hooks.

### Anomaly mode

Anomaly mode is enabled by `torch.autograd.set_detect_anomaly(True)` or `with torch.autograd.detect_anomaly():`, which wraps `DetectAnomalyGuard` in C++. It is a pair of global static flags, not thread-local state, so it affects every thread. It is reference counted: nested guards work, and the flag turns off when the last guard exits.

When it is on:

1. Every `Node` constructor calls `metadata()->store_stack()`. `AnomalyMetadata::store_stack` records `c10::get_backtrace(1)`.
2. The node looks up the currently executing forward node and calls `assign_parent`, so a chain of forward ops can be printed.
3. In `evaluate_function`, if anomaly mode is on and `should_check_nan()` is true, every output gradient is scanned for NaN. A NaN raises with the node name and output index.
4. If a node throws, `GraphTask::set_exception_without_signal` calls `fn->metadata()->print_stack(fn->name())`. The warning shows the forward traceback of the failing node and of each parent that induced it.

The cost is large: a Python or C++ backtrace per node, plus a NaN scan per output. The guard prints a warning that says it is for debugging only.

### The profiler

`Node::operator()` checks `at::getStepCallbacksUnlessEmptyInline(at::RecordScope::BACKWARD_FUNCTION)`. When a profiler is active:

- A `RecordFunction` guard is created for the node.
- `guard.setForwardThreadId(thread_id_)` links the backward event to the thread that ran the forward op.
- `guard.before(name(), sequence_nr())`, or the version with input tensors, opens the event. The sequence number is the second correlation key.

The matching forward event is recorded by the generated forward wrapper or by `THPFunction_apply` (custom Functions), which uses `at::RecordFunction` with `RecordScope::FUNCTION` and the same sequence number. The profiler UI groups forward and backward events by these two keys.

`torch.autograd.profiler.profile(...)` exposes the events, and `record_function("name")` lets users add their own ranges. The kineto backend writes the trace that tools such as Chrome tracing or TensorBoard display.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `AnomalyMode` | `anomaly_mode.h` | static `_enabled`, `_check_nan` | Global debug switch |
| `DetectAnomalyGuard` | `anomaly_mode.h` | `prev_check_nan_` | RAII reference-counted guard |
| `AnomalyMetadata` | `anomaly_mode.h` | `traceback_`, `parent_` | Forward trace of one node |
| `Node` | `node.h` | `pre_hooks_`, `tensor_pre_hooks_`, `retains_grad_hooks_`, `post_hooks_`, `anomaly_metadata_` | Hook containers |
| `GraphTask` | `graph_task.h` | `exec_info_`, `captured_vars_`, `final_callbacks_` | Backward run state |
| `Node` (Python) | `torch/autograd/graph.py` | ABC over C++ nodes | User-facing grad_fn API |

## Pseudocode

```python
# simplified from torch/autograd/__init__.py

def backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False, inputs=None):
    tensors = tupleify(tensors)
    grad_tensors = _make_grads(tensors, grad_tensors)     # ones for scalar outputs
    if retain_graph is None:
        retain_graph = create_graph
    _engine_run_backward(tensors, grad_tensors, retain_graph, create_graph,
                         inputs or (), allow_unreachable=True,
                         accumulate_grad=True)

def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False,
         allow_unused=None, is_grads_batched=False, materialize_grads=False):
    outputs, inputs = tupleify(outputs), tupleify(inputs)
    grad_outputs = _make_grads(outputs, grad_outputs)
    if retain_graph is None:
        retain_graph = create_graph
    if is_grads_batched:
        result = vmap(lambda gO: _engine_run_backward(
            outputs, gO, retain_graph, create_graph, inputs,
            allow_unused, accumulate_grad=False))(grad_outputs)
    else:
        result = _engine_run_backward(outputs, grad_outputs, retain_graph,
                                      create_graph, inputs, allow_unused,
                                      accumulate_grad=False)
    return _materialize(result) if materialize_grads else result

def _engine_run_backward(t_outputs, *args, **kwargs):
    if debug_logging():
        unregister = _register_logging_hooks_on_whole_graph(t_outputs)
    try:
        return Variable._execution_engine.run_backward(t_outputs, *args, **kwargs)
    finally:
        if debug_logging():
            unregister()
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `retain_graph=True` | `backward`, `grad` | Keep saved tensors |
| `create_graph=True` | `backward`, `grad` | Record the backward ops |
| `inputs=` | `backward` | Restrict and capture gradients |
| `allow_unused=True` | `grad` | Return `None` instead of raising for unused inputs |
| `materialize_grads=True` | `grad` | Fill unused inputs with zeros |
| `is_grads_batched=True` | `grad` | Vectorize over a batch of seed vectors |
| `torch.autograd.set_detect_anomaly(True, check_nan=...)` | `anomaly_mode` | Enable anomaly mode |
| `torch.autograd.profiler.profile(...)` | `torch.autograd.profiler` | Record forward and backward events |
| `torch.autograd.set_multithreading_enabled(bool)` | `grad_mode.py` | Controls engine threads |

## How it connects

- Section 02 defines the hook containers on `Node` and the `Edge`/`GraphRoot` used to seed the engine.
- Section 04 exposes saved tensor hooks through the same Python layer.
- Section 05 runs the hooks and the node in `call_function`.
- Section 06 calls the post-accumulate-grad hook.
- Section 07 defines `THPFunction` and the Python Function machinery that `Node` wraps.
- Section 11 uses `grad` and `vjp` under functorch transforms instead of `backward`.
- Section 14 replaces the eager engine run with a compiled backward.

## Not confirmed

- I did not test hook ordering at runtime; the order is taken from `call_function` and the `NOTE [Hooks ordering]` comment.
- The profiler correlation is described from `Node::operator()` and `THPFunction_apply`; the kineto UI grouping was not observed.
- Anomaly mode's cost was not measured.
- `register_multi_grad_hook` was read only at its public surface.
