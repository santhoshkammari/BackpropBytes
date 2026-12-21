# 07. Python bindings and custom Functions

> Scope: `torch/csrc/autograd/python_variable.h`, `python_variable.cpp`, `python_function.h`, `python_function.cpp`, `custom_function.h`, `python_engine.cpp`, `python_autograd.cpp`, `torch/autograd/function.py`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    subgraph PySide["Python"]
        T["torch.Tensor"] --> F["autograd.Function subclass"]
        F -->|"apply()"| AP["THPFunction_apply"]
        CTX["ctx (BackwardCFunction)"] --> F
    end
    subgraph CSide["C++"]
        AP --> UI["unpack_input: vars, edges, flags"]
        UI --> PN["PyNode (Node subclass)"]
        AP --> FWD["forward() under no_grad"]
        FWD --> PO["process_outputs"]
        PO --> WO["_wrap_outputs: grad_fn on outputs"]
        WO --> SV["save variables on ctx"]
        PN --> ENG["Engine"]
        ENG -->|"backward"| PN
        PN -->|"PyNode::apply"| PYAPPLY["ctx.apply -> backward()"]
        PYAPPLY --> RET["grad tuple -> variable_list"]
        RET --> ENG
    end
    TV["THPVariable (PyObject + at::Tensor)"] -.-> T
```

Two bridges meet here. One bridges C++ tensors and Python objects (`THPVariable`). The other bridges C++ graph nodes and Python `autograd.Function` objects (`PyNode` and `THPFunction`). A custom `Function` is therefore both a Python object and a real node in the C++ graph.

## What this part does

Sections 01 to 06 are C++. Users live in Python. This part explains the boundary:

- every `torch.Tensor` in Python is a `THPVariable` that owns an `at::Tensor`;
- every Python-defined `torch.autograd.Function` becomes a `PyNode` in the autograd graph;
- every C++ custom `Function<T>` becomes a `CppNode<T>`;
- backward calls from Python enter the engine through `backward` / `grad`, and gradients come back as Python tensors.

The design rule is that Python does not get its own autograd implementation. It plugs into the same `Node`, `SavedVariable` and `Engine` that generated kernels use. This is why a custom Function can mix freely with built-in ops in one graph.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/python_variable.h` | `THPVariable`: `cdata`, `backward_hooks`, `post_accumulate_grad_hooks` |
| `torch/csrc/autograd/python_variable.cpp` | Tensor type init, wrap/unpack, attribute getters and setters |
| `torch/csrc/autograd/python_function.h` | `THPFunction` context and `PyNode` |
| `torch/csrc/autograd/python_function.cpp` | `apply`, `process_outputs`, `PyNode::apply`, saved-tensor plumbing |
| `torch/csrc/autograd/custom_function.h` | `AutogradContext`, `CppNode<T>`, `Function<T>`, `_wrap_outputs` |
| `torch/csrc/autograd/python_engine.cpp` | `PythonEngine`: hooks, GIL rules, backward entry |
| `torch/csrc/autograd/python_autograd.cpp` | Module init: types, functions, `torch._C._functions` |
| `torch/autograd/function.py` | The Python `Function`, `FunctionCtx`, `BackwardCFunction`, `once_differentiable` |
| `torch/autograd/__init__.py` | `backward`, `grad`, `set_materialize_grads` wrappers |

## How it works, step by step

### THPVariable: the Python face of a tensor

A Python tensor is not a separate tensor type. It is a wrapper:

```cpp
struct THPVariable {
  PyObject_HEAD
  at::Tensor cdata;
  PyObject* backward_hooks = nullptr;
  PyObject* post_accumulate_grad_hooks = nullptr;
};
```

`cdata` is the C++ tensor, which is a handle to a `TensorImpl` (section 01). The hook fields hold the Python lists created by `tensor.register_hook` and `tensor.register_post_accumulate_grad_hook`.

The association is two-way and unique. `TensorImpl` has a `PyObjectSlot` that stores the Python wrapper. `THPVariable_Wrap(tensor)` checks the slot first: if a wrapper exists and is alive, it returns it with an incref; otherwise it creates one and stores it. `THPVariable_Unpack(obj)` reads `cdata`. The ownership rules use the same "kHasPyObject" machinery as other C++/Python pairs in PyTorch, so neither side leaks the other.

Python attributes are mostly views into the C++ metadata:

| Python | C++ path |
| - | - |
| `tensor.grad` | `AutogradMeta::grad_` |
| `tensor.grad_fn` | `AutogradMeta::grad_fn_` |
| `tensor.requires_grad` | `requires_grad_ || grad_fn_` |
| `tensor.is_leaf` | `grad_fn_ == nullptr` |
| `tensor.version` | `VariableVersion::current_version()` |
| `tensor._base` | `DifferentiableViewMeta::base_` |

### Function and ctx

A user writes:

```python
class MyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x * w

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        return grad_out * w, grad_out * x
```

The metaclass `FunctionMeta` reads the class and builds a sibling `_backward_cls`, an instance of `BackwardCFunction`. `BackwardCFunction` is the `ctx` object. It inherits the C extension base `_C._FunctionBase`, which is `THPFunctionType` in C++.

Calling `MyFn.apply(x, w)` runs `THPFunction_apply(cls, args, kwargs)`. Note that `apply` is bound to the class, not to an instance; the `ctx` is created fresh per call.

### THPFunction_apply, step by step

1. **Resolve arguments.** Keyword arguments are bound to positional ones with `resolve_kwargs_to_positional`. If `setup_context` is defined and the class is a subclass of `Function`, default arguments are bound first.
2. **Unpack inputs.** `unpack_input(inputs, ...)` walks the Python arguments, collects tensors into `input_vars`, builds `next_edges` with `gradient_edge` for each, notes which inputs need gradients, and records which positions were tensors (`is_variable_input`).
3. **Create ctx.** `backward_cls()` constructs a `BackwardCFunction`. Its `cdata` field is a `PyNode`, created with `make_intrusive`. The `PyNode` points back to the `THPFunction` through the `PyObjectSlot`.
4. **Wire the node.** `cdata->set_next_edges(std::move(next_edges))`, and `needs_input_grad` / `is_variable_input` are stored on the ctx.
5. **Call forward.** Inside `AutoGradMode(false)` and `at::AutoFwGradMode(false)`. The forward pass of a custom Function runs with autograd disabled; the user is responsible for the backward formula. If the class overrides `setup_context`, `forward` is called without `ctx`, then `setup_context(ctx, inputs, output)` is called.
6. **Process outputs.** `process_outputs` wraps the raw output tensors into `THPVariable`s, attaches a `grad_fn`, saves tensors on the ctx, and returns the wrapped outputs.

The `is_executable` flag is true when any input required grad. If it is false, the node is still created but no graph is attached to the outputs.

The whole round trip:

```mermaid
sequenceDiagram
    participant P as Python user
    participant A as THPFunction_apply
    participant C as BackwardCFunction (ctx)
    participant N as PyNode
    participant E as Engine
    P->>A: MyFn.apply(x)
    A->>A: bind kwargs, unpack_input -> input_vars + next_edges
    A->>C: backward_cls() creates ctx
    C->>N: make_intrusive PyNode
    A->>N: set_next_edges
    A->>A: forward under no-grad + no-fw-grad
    A->>A: process_outputs -> _wrap_outputs
    A->>N: save SavedVariables, fire node creation hooks
    A-->>P: outputs with grad_fn = PyNode
    E->>N: apply(grad_output) during backward
    N->>C: GIL, to_py_args, ctx.apply
    C->>P: user backward(ctx, grad)
    P-->>C: tuple of gradients
    C->>N: to_variable_list, truncate trailing None
    N-->>E: variable_list or error
```

### process_outputs and _wrap_outputs

`process_outputs` does three things in order:

1. Collect the tensors the user asked to save (`ctx.save_for_backward`) and the dirty and non-differentiable sets.
2. Call `_wrap_outputs`.
3. Save the tensors as `SavedVariable`s on the node, then fire node creation hooks.

`_wrap_outputs` is shared by the Python and C++ custom Function paths. It takes the raw outputs and:

- for each differentiable output, sets its gradient edge to the `PyNode` (or to a `CopySlices` node when a dirty input forced a rebase);
- for each output marked non-differentiable, leaves it without a `grad_fn`;
- for dirty inputs, checks that the input's version counter changed as expected and raises if the user mutated an input that was also saved, or rebases history when the input was a view;
- returns the wrapped outputs.

The ordering comment in the code is important: saved variables are created **after** the outputs have their `grad_fn`, because a saved output must reference the finished node.

### PyNode::apply: the backward call

When the engine reaches the node, `PyNode::apply(inputs)` runs:

1. Acquire the GIL.
2. Convert the C++ `variable_list` into a Python tuple of tensors (`to_py_args`), or a mutable list when `boxed_grads_call` is set.
3. Call `ctx.apply(...)`, which is `BackwardCFunction` and dispatches to the user's `backward`.
4. Convert the returned tuple back into a `variable_list` (`to_variable_list`).

Two checks shape the result:

- Extra trailing `None`s are truncated. Returning more values than inputs is allowed if the extras are `None`.
- The remaining count must equal the number of forward inputs. Otherwise it raises "returned an incorrect number of gradients".

Non-tensor inputs still occupy a position. The returned gradient for them must be `None`, and `is_variable_input` filters them out before the result goes back to the engine.

### save_for_backward and saved_tensors

`ctx.save_for_backward(*tensors)` is a Python method on `FunctionCtx`. It stores the tuple in `THPFunction::to_save`.

The C++ conversion happens later, in `_save_variables`: each tensor becomes a `SavedVariable` (section 04) and is appended to `THPFunction::saved_variables`.

`ctx.saved_tensors` unpacks them on demand:

```cpp
PyObject* THPFunction_saved_tensors(THPFunction* self, void* _unused) {
  TORCH_CHECK(!self->saved_tensors_accessed_and_cleared, ...);
  if (self->saved_for_forward) return Py_NewRef(self->saved_for_forward);
  PyObject* result = unpack_saved_variables(self, [](const Variable& var) {
    return THPVariable_Wrap(var);
  });
  if (self->clear_saved_tensors_on_access) {
    self->saved_variables.clear();
    self->saved_tensors_accessed_and_cleared = true;
  }
  return result;
}
```

The version check from section 04 happens inside `SavedVariable::unpack`, so a user who mutates a saved tensor in place gets the standard error with the standard hint.

`clear_saved_tensors_on_access` is a class flag. When true, the buffers are freed as soon as `saved_tensors` is read, which lowers peak memory for functions with a long backward.

### mark_dirty, mark_non_differentiable, materialize

| API | Field | Effect |
| - | - | - |
| `ctx.mark_dirty(x)` | `dirty_tensors` | Says the input was modified in place; outputs that alias it are wrapped through `CopySlices` |
| `ctx.mark_non_differentiable(y)` | `non_differentiable` | Leaves `y` without a `grad_fn` |
| `ctx.set_materialize_grads(bool)` | `materialize_grads` | Whether undefined incoming grads become zeros before `backward` |
| `ctx.set_output_grad_dtype(...)` | `output_grad_dtypes` | Declares grad dtypes for outputs |
| `torch.autograd.function.once_differentiable` | decorator | Raises if `backward` runs with grad mode enabled |

Dirty inputs are checked against saved tensors. If the same tensor is both saved and modified, PyTorch raises, because the saved value would be wrong. This is the "one of the variables needed for gradient computation has been modified" error, detected earlier and with a better message.

### C++ custom Functions

`torch::autograd::Function<T>` is the C++ equivalent. The user implements static `forward(AutogradContext*, ...)` and static `backward(AutogradContext*, variable_list)`.

`AutogradContext` holds:

| Field | Meaning |
| - | - |
| `saved_data` | Map of string to `IValue`, for non-tensor data |
| `saved_variables_` | The `SavedVariable`s from `save_for_backward` |
| `to_save_` | Tensors waiting to be converted |
| `dirty_inputs_` | Inputs modified in place |
| `non_differentiable_` | Outputs without gradients |
| `materialize_grads_` | Zero-fill flag |
| `grad_fn_` | Weak pointer to the owning node |
| `has_freed_buffers_` | Set by `release_variables` |

`CppNode<T>::apply` locks the node mutex and calls `CppNode_apply_functional<T>`:

1. For each incoming gradient, use it, or create a zero with `VariableInfo::zeros` when it is undefined and `materialize_grads_` is true.
2. Call `T::backward(&ctx_, backward_inputs)`.
3. Truncate extra undefined outputs and check the count.
4. Drop positions that were not tensors in the forward.

`CppNode<T>::release_variables` clears `saved_variables_` under the mutex. `release_resources` destroys and reconstructs `ctx_` in place, since it is not copyable or movable.

### Compiled autograd support

Both bridges can be traced by compiled autograd (section 14):

- `PyNode::compiled_args` records the saved variables, flags, input metadata and a `_compiled_autograd_key` tuple that identifies the Python Function class.
- `PyNode::apply_with_saved` runs the backward with graph inputs instead of the real saved tensors.
- `CppNode<T>::compiled_args` and `apply_with_saved` do the same for C++ custom Functions. Each call binds the C++ backward as a function in the Python compiler interface.

`is_traceable` is the opt-in: a Python `Function` with `is_traceable = True`, or a C++ `Function<T>` with `static constexpr bool is_traceable = true`, can be captured. If it is false, compiled autograd falls back to running the node eagerly.

### functorch interaction

If a functorch transform is active (`vmap`, `grad`, `jvp`, ...), `THPFunction_apply` routes to `call_custom_function_call` instead of the normal path. A `Function` used under transforms must define `setup_context`, or PyTorch raises a clear error. This is why the "old-style" `forward(ctx, ...)` signature is discouraged in new code.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `THPVariable` | `python_variable.h` | `cdata`, `backward_hooks`, `post_accumulate_grad_hooks` | Python tensor object |
| `THPFunction` | `python_function.h` | `to_save`, `non_differentiable`, `dirty_tensors`, `materialize_grads`, `saved_variables`, `cdata`, `is_variable_input`, `has_freed_buffers` | Python ctx |
| `PyNode` | `python_function.h` | Inherits `Node`; back-pointer to `THPFunction` | Graph node for a Python Function |
| `AutogradContext` | `custom_function.h` | `saved_data`, `saved_variables_`, `dirty_inputs_`, `non_differentiable_`, `materialize_grads_`, `grad_fn_` | C++ ctx |
| `CppNode<T>` | `custom_function.h` | `ctx_`, `is_variable_input_`, `input_info_`, `output_info_` | Graph node for a C++ Function |
| `UnpackedInput` | `python_function.cpp` | `input_vars`, `input_tuple`, `next_edges`, `needs_input_grad`, `is_variable_input` | Decoded forward arguments |

## Pseudocode

```python
# simplified from THPFunction_apply and PyNode::apply

def THPFunction_apply(cls, *args):
    inputs = resolve_kwargs_to_positional(cls, args)
    unpacked = unpack_input(inputs)          # tensors, next_edges, needs_input_grad
    ctx = cls._backward_cls()                # BackwardCFunction instance
    node = ctx.cdata                        # PyNode
    node.set_next_edges(unpacked.next_edges)
    ctx.needs_input_grad = unpacked.needs_input_grad
    ctx.is_variable_input = unpacked.is_variable_input
    with torch.no_grad(), torch.autograd.forward_ad._set_fwd_grad_enabled(False):
        if has_setup_context(cls):
            raw = cls.forward(*inputs)
            cls.setup_context(ctx, inputs, raw)
        else:
            raw = cls.forward(ctx, *inputs)
    outputs = wrap_outputs(raw, node, ctx)   # attach grad_fn, handle dirty/non-diff
    save_saved_variables(ctx)               # SavedVariable for each saved tensor
    fire_node_creation_hooks(node)
    return outputs[0] if single else outputs

def PyNode_apply(self, grads):
    with gil:
        args = tuple(grads)
        result = self.ctx.apply(*args)        # calls user's backward
        result = ensure_tuple(result)
        result = truncate_extra_nones(result)
        assert len(result) == len(self.is_variable_input)
        return [g for g, is_var in zip(result, self.is_variable_input) if is_var]

def backward(tensors, grad_tensors=None, retain_graph=False, create_graph=False):
    # frontend in torch/autograd/__init__.py, then:
    roots, inputs = make_grads(tensors, grad_tensors)
    return torch._C._Engine_run_backward(roots, inputs, retain_graph, create_graph)
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `ctx.save_for_backward(*t)` | Python / C++ | Saved tensors for backward |
| `ctx.mark_dirty(x)` | Python / C++ | Declares in-place modification |
| `ctx.mark_non_differentiable(y)` | Python / C++ | Removes grad from an output |
| `ctx.set_materialize_grads(bool)` | Python / C++ | Zero-fills undefined incoming grads |
| `torch.autograd.set_materialize_grads(bool)` | Global default | Same, for all functions |
| `is_traceable = True` | Function class | Allows compiled autograd to trace it |
| `clear_saved_tensors_on_access` | Function class | Frees saved buffers at first access |
| `boxed_grads_call` | Function class | Passes grads as a mutable list |
| `torch.autograd.function.once_differentiable` | Decorator | Forbids double backward through this function |

## How it connects

- Section 01 defines `THPVariable`'s payload and the `PyObjectSlot` association.
- Section 02 defines the `Node` base that `PyNode` and `CppNode` implement.
- Section 04 defines `SavedVariable`, used by both contexts.
- Section 05 runs the nodes and enters Python through `PyNode::apply`.
- Section 06 is the leaf node that receives gradients at the end.
- Section 08 covers the hook and anomaly APIs exposed to Python.
- Section 10 and 11 interact with `setup_context` requirements under transforms.
- Section 12 and 14 trace these nodes with `make_fx` and compiled autograd.

## Not confirmed

- I did not enumerate every method in `python_variable.cpp`; the attribute table described here is a sample.
- The exact ownership protocol of `PyObjectSlot` is summarized from comments, not from a leak test.
- I did not run a custom Function under `vmap` or compiled autograd; those paths are read from the code.
- The count-check error strings are quoted from the code but may vary by release.
