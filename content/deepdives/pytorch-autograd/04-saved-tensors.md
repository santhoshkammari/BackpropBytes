# 04. Saved tensors and versioning

> Scope: `torch/csrc/autograd/saved_variable.h`, `saved_variable.cpp`, `saved_variable_hooks.h`, `python_saved_variable_hooks.cpp`, `python_saved_variable_hooks.h`, `variable_info.h`, `variable_info.cpp`, `torch/autograd/graph.py`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart LR
    F["Forward: y = x.mul(w)"] --> S["SavedVariable(x, is_output=false)"]
    S --> M{"hooks?"}
    M -->|no| O{"output or non-leaf?"}
    O -->|no| ORIG["data_ = x (original)"]
    O -->|yes| TD["data_ = x.tensor_data()"]
    M -->|yes| PH["pack_hook(x) -> arbitrary object"]
    ORIG --> N["MulBackward0.other_"]
    TD --> N
    PH --> N
    N --> B["Backward: apply()"]
    B --> U["SavedVariable::unpack()"]
    U --> V{"version == saved?"}
    V -->|no| ERR["RuntimeError: modified in place"]
    V -->|yes| OK["tensor for the formula"]
    U --> UH["unpack_hook(packed)"]
```

A saved tensor is a snapshot with a receipt. The receipt is the version counter. If the tensor changed between forward and backward, unpack fails loudly instead of producing a wrong gradient.

## What this part does

A backward formula needs values from the forward pass. For `y = x * w`, the gradient for `x` is `grad * w`, so `w` must survive until backward. For `sin`, the gradient is `grad * cos(x)`, so `x` or `cos(x)` must survive.

Keeping whole tensors alive is expensive. Keeping them alive forever leaks memory. Keeping them alive incorrectly produces silent wrong answers when the user mutates them.

`SavedVariable` solves all three problems:

- It stores a reference to the tensor, or enough metadata to rebuild it.
- It records the tensor's version counter at save time and checks it at unpack time.
- It can release its data after backward, and it reports a clear error if the user tries to backward twice.

It also supports a user hook API: `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` lets the user replace the stored object with anything, for example a CPU copy of a GPU tensor.

`VariableInfo` is a smaller companion. It stores only shape, dtype, device and layout, so the engine can create a zero gradient when a backward node receives an undefined input gradient.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/saved_variable.h` | `SavedVariable` class, `ERR_BACKWARD_TWICE` |
| `torch/csrc/autograd/saved_variable.cpp` | Save, unpack, version check, hook registration, reset |
| `torch/csrc/autograd/saved_variable_hooks.h` | `SavedVariableHooks` interface: pack, unpack, retrieve for compiled autograd |
| `torch/csrc/autograd/python_saved_variable_hooks.h` | `PySavedVariableHooks`, `PyDefaultSavedVariableHooks` |
| `torch/csrc/autograd/python_saved_variable_hooks.cpp` | Calls Python `pack_hook` / `unpack_hook` around the GIL |
| `torch/csrc/autograd/variable_info.h` | `VariableInfo`: layout, device, dtype, sizes, `zeros()` |
| `torch/csrc/autograd/variable_info.cpp` | `zeros()` uses `zeros_like` for subclasses, `zeros` otherwise |
| `torch/autograd/graph.py` | Python API: `saved_tensors_hooks`, `save_on_cpu`, `disable_saved_tensors_hooks` |
| `torch/csrc/autograd/engine.cpp` | Calls `will_release_variables` and `release_variables` around `apply` |
| `torch/csrc/autograd/function.cpp` | `release_resources` walks a node's variables |

## How it works, step by step

### When a tensor is saved

The generated backward class from section 03 has one `SavedVariable` member per saved input or output. The wrapper fills it during the forward pass, inside `save_variables` for inputs and `emit_save_outputs` for outputs.

The constructor signature is:

```cpp
SavedVariable(const Variable& variable, bool is_output, bool is_inplace_on_view = false);
```

The three arguments matter:

- `is_output` is true when the saved tensor is an output of the forward op. This is the dangerous case for reference cycles: the output's `grad_fn` is the node that is being constructed, so saving the output on that node would make a cycle.
- `is_inplace_on_view` is true for the special case of an in-place op on a view. The saved tensor must not hold a strong reference to its `grad_fn`, because that would keep the graph alive. A weak pointer is used instead.
- The variable itself. It may be undefined, which happens when an optional argument is `None`.

### The three storage strategies

The constructor picks one of three cases.

**Case 1: hooks are enabled.** `at::SavedTensorDefaultHooks::is_enabled()` is true when the user is inside `torch.autograd.graph.saved_tensors_hooks`. The constructor saves metadata, then calls `set_hooks_and_pack_data`. That method:

1. Moves the hooks into `hooks_`.
2. Enters `at::NoGradGuard`.
3. Reads the current version counter.
4. Calls `hooks_->call_pack_hook(data.detach() or data)`.
5. Checks that the version counter did not change. A pack hook must not mutate its input.

The packed object is stored inside the hook object, not in `data_`. For the Python hooks, `PySavedVariableHooks::call_pack_hook` acquires the GIL, wraps the tensor as a `THPVariable`, calls the Python function, and keeps the resulting Python object in a `SafePyObject`.

**Case 2: the tensor is a leaf or not an output.** Then there is no cycle risk, so `saved_original_ = true` and `data_ = variable`. This is the cheap path: the original tensor is kept as is.

**Case 3: the tensor is a non-leaf output.** Saving it would create a cycle, because its `grad_fn` is the node that owns the `SavedVariable`. The constructor calls `save_metadata(variable)` and stores `data_ = variable.tensor_data()`. `tensor_data()` returns a tensor that shares storage but has no autograd metadata. To rebuild the variable at unpack time, the metadata must be saved separately.

### What the metadata holds

`save_metadata` records:

| Field | When | Why |
| - | - | - |
| `output_nr_` | Always | Which output slot of `grad_fn` the tensor is |
| `grad_accumulator_` | Leaf | Reattach the leaf accumulator after unpack |
| `requires_grad_` | Leaf | Rebuild `requires_grad` |
| `grad_fn_` | Non-leaf, non-output | Rebuild the edge at unpack time |
| `fw_grad_` | When a forward tangent exists | Reattach the forward-mode tangent |
| `saved_version_` | Always in the constructor | The receipt |

The `fw_grad_` field is a `shared_ptr<ForwardGrad>`. The comment in the header is explicit that this pointer must never be shared with the saved tensor or the unpacked tensor. It is a separate container for the tangent.

### Unpacking and the version check

`unpack(saved_for)` runs during backward, inside the generated `apply`. Its steps:

1. If the object was default constructed, return an undefined tensor.
2. If `data_` is not defined, `TORCH_CHECK(hooks_, ERR_BACKWARD_TWICE)`. This is the "backward through the graph a second time" error. It happens because `reset_data()` already ran.
3. Find `grad_fn`: the weak pointer for in-place-on-view, the data's own `grad_fn` when the original was saved, or the stored `grad_fn_` when hooks are active.
4. If the tensor is a non-leaf and no `grad_fn` was found, require `saved_for` to be passed in. This is the case where the user did `detach_()` in place, which is not supported.
5. If there are no hooks, compare `saved_version_` with `impl::version_counter(data_).current_version()`.
6. If they differ, build the error message and throw.
7. If the original was saved, return it directly.
8. Otherwise call the unpack hook if present, rebuild the variable with `make_variable(data, Edge(grad_fn, output_nr_))`, reattach the grad accumulator, the version counter and the forward tangent, and return it.

The error message is long on purpose. It prints the tensor, its sizes, the node that produced it, the current version and the expected version. It then adds a hint:

- if anomaly mode is off: enable it with `torch.autograd.set_detect_anomaly(True, check_nan=False)`;
- if anomaly mode is on: the backtrace above shows the guilty operation.

The version counter is shared by all views of the same storage (section 01). So mutating any view bumps the version seen by a `SavedVariable` saved from another view. This is what makes the check reliable.

The check is skipped when hooks are active. The comment says why: the user's pack hook may store something that is not the tensor, so the version of `data_` is meaningless. The pack hook is itself checked for in-place mutation once, at pack time.

The life of one saved tensor, as a sequence:

```mermaid
sequenceDiagram
    participant F as Forward wrapper
    participant SV as SavedVariable
    participant VC as version counter (storage)
    participant N as Backward node
    participant U as Mutating op
    participant E as Engine
    F->>SV: save x (constructor records saved_version_)
    SV->>VC: read current_version()
    SV-->>F: stored on grad_fn
    U->>VC: in-place op increments version
    E->>N: apply(grad_output)
    N->>SV: unpack(saved_for)
    SV->>VC: current_version()
    alt versions differ
        SV-->>N: throw "modified by an inplace operation"
    else versions match
        SV-->>N: tensor rebuilt with Edge(grad_fn, output_nr)
    end
    E->>N: keep_graph false? release_variables()
    N->>SV: reset_data()
    Note over SV: a second backward now hits ERR_BACKWARD_TWICE
```

### Releasing saved data

`reset_data()` does three things: reset the hooks, reset `grad_fn_`, reset `data_`.

The engine calls `Node::release_variables()` after `apply` when `keep_graph` is false. `Node::release_variables()` is virtual and empty by default; each generated backward class overrides it to reset its `SavedVariable` members. `will_release_variables()` runs before `apply` so that nodes can prepare, for example by moving data to the right device.

If the user calls `backward(retain_graph=True)`, the data is not released, and a second backward works. If not, the second backward hits `ERR_BACKWARD_TWICE`.

### Saved tensor hooks

The hooks live in a thread-local stack in ATen, managed by `SavedTensorDefaultHooks`. `torch.autograd.graph.saved_tensors_hooks` is a context manager that pushes a `(pack_hook, unpack_hook)` pair on enter and pops it on exit. `disable_saved_tensors_hooks` pushes a no-op pair so that inner code can opt out.

`PyDefaultSavedVariableHooks::push_hooks` and `pop_hooks` move the Python functions across the boundary as `SafePyObject`, which carries the owning interpreter. `get_hooks` turns the current pair into a `PySavedVariableHooks` when a `SavedVariable` is constructed.

Two practical consequences:

- The hooks run for **every** saved tensor in their scope, including those saved by built-in ops and those saved by `ctx.save_for_backward` in a custom `Function`.
- The pack hook output is opaque. Anything that needs the original tensor, such as the version check, is skipped.

`save_on_cpu` in `torch/autograd/graph.py` is a ready-made subclass: its pack hook moves the tensor to CPU (pinning memory if asked), and its unpack hook moves it back to the saved device.

### VariableInfo and materialized gradients

`VariableInfo` stores `layout`, `device`, `scalar_type`, `size`, `requires_grad`, `is_empty` and optionally the tensor itself.

`zeros(device_guard)` returns:

- an undefined tensor if `is_empty`;
- `zeros_like(the_var)` if the tensor was kept (needed for tensor subclasses and nested tensors);
- `at::zeros_symint(size, options)` otherwise.

Where is it used? In the generated `apply` of ops with several differentiable inputs and in `CppNode::apply` (section 07). If an input gradient is undefined and the user asked for materialized gradients (`torch.autograd.set_materialize_grads(True)`, the default), the node creates a zero tensor with the right metadata. This keeps downstream formulas simple: they never see a missing gradient.

### Interaction with inference mode

The constructor refuses inference tensors:

```
Inference tensors cannot be saved for backward. Please do not use Tensors
created in inference mode in computation tracked by autograd.
```

Inference tensors have no version counter (section 09). Without a version counter the receipt cannot be written, so the check could not be trusted. The note in the code explains the workaround: clone the tensor to get a normal tensor, or use `no_grad` instead.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `SavedVariable` | `saved_variable.h` | `data_`, `fw_grad_`, `weak_grad_fn_`, `saved_version_`, `output_nr_`, `saved_original_`, `is_leaf_`, `is_output_`, `is_inplace_on_view_`, `hooks_`, `grad_fn_`, `grad_accumulator_`, `requires_grad_` | Snapshot with a version receipt |
| `SavedVariableHooks` | `saved_variable_hooks.h` | `call_pack_hook`, `call_unpack_hook`, `retrieve_unpack_hook_data` | Abstract hook interface |
| `PySavedVariableHooks` | `python_saved_variable_hooks.h` | `pack_hook_`, `unpack_hook_`, `data_` | Python implementation |
| `PyDefaultSavedVariableHooks` | same | static push/pop/get | Bridge to the ATen TLS stack |
| `VariableInfo` | `variable_info.h` | `layout`, `device`, `scalar_type`, `size`, `requires_grad`, `is_empty`, `the_var` | Metadata for a zero gradient |
| `ForwardGrad` | `forward_grad.h` | per-level tangent values | Forward-mode state saved along with the tensor |

## Pseudocode

```python
# simplified from saved_variable.cpp

def save(variable, is_output, is_inplace_on_view=False):
    if not variable.defined():
        return SavedVariable()            # was_default_constructed_ = True
    assert not variable.is_inference()
    s = SavedVariable()
    s.saved_version_ = variable._version()
    s.is_leaf_ = variable.is_leaf()
    s.is_output_ = is_output
    s.is_inplace_on_view_ = is_inplace_on_view
    if is_inplace_on_view:
        s.weak_grad_fn_ = variable.grad_fn()   # weak, avoid a cycle
    hooks = current_saved_tensors_hooks()
    if hooks:
        s.save_metadata(variable)
        with no_grad():
            v = variable._version()
            s.hooks_ = hooks
            s.hooks_.pack(variable.detach())
            assert variable._version() == v, "pack hook mutated its input"
        return s
    if not is_output or is_leaf:
        s.saved_original_ = True
        s.data_ = variable
        return s
    s.save_metadata(variable)
    s.data_ = variable.tensor_data()       # shares storage, no autograd meta
    return s

def unpack(s, saved_for=None):
    if s.was_default_constructed:
        return None
    if not s.data_.defined() and not s.hooks_:
        raise RuntimeError(ERR_BACKWARD_TWICE)
    grad_fn = s.weak_grad_fn_.lock() if s.is_inplace_on_view else \
               (s.data_.grad_fn() if s.saved_original_ and not s.hooks_ else s.grad_fn_)
    if not s.is_leaf_ and not grad_fn:
        if not saved_for:
            raise RuntimeError("saved tensor was detached in-place")
        grad_fn = saved_for
    if not s.hooks_:
        if s.saved_version_ != s.data_._version():
            raise RuntimeError("modified by an inplace operation ... "
                               f"is at version {s.data_._version()}; "
                               f"expected version {s.saved_version_}")
    if s.saved_original_ and not s.hooks_:
        return s.data_
    data = s.hooks_.unpack() if s.hooks_ else s.data_
    if not grad_fn and not s.requires_grad_ and not data.requires_grad:
        return data
    var = make_variable(data, Edge(grad_fn, s.output_nr_)) if grad_fn else make_variable(data, s.requires_grad_)
    var.set_grad_accumulator(s.grad_accumulator_)
    var.set_version_counter(data.version_counter())
    return var
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` | `torch/autograd/graph.py` | Replaces stored objects in its scope |
| `torch.autograd.graph.save_on_cpu(pin_memory=False)` | same | Moves saved tensors to CPU and back |
| `torch.autograd.graph.disable_saved_tensors_hooks(message)` | same | Turns hooks off for inner code |
| `torch.autograd.set_multithreading_enabled` | unrelated but adjacent | Controls engine threading, not saving |
| `retain_graph=True` | `backward` / `grad` | Skips `release_variables`, so saved tensors stay |
| `torch.autograd.set_materialize_grads(bool)` | `torch/autograd/__init__.py` | Controls whether undefined grads become zeros |

## How it connects

- Section 01 defines the version counter and the view metadata that make the receipt possible.
- Section 03 generates the `SavedVariable` members and calls `save_variables`.
- Section 05 calls `release_variables` and runs the unpack during `apply`.
- Section 06 has no saved tensors: `AccumulateGrad` only writes `.grad`.
- Section 07 exposes `ctx.save_for_backward` and the saved tensor hook API to Python.
- Section 08 handles anomaly mode, which changes the error hint.
- Section 09 explains why inference tensors have no version counter.
- Section 14 uses `retrieve_unpack_hook_data` to trace pack and unpack into a compiled backward.

## Not confirmed

- The ATen header that declares `SavedTensorDefaultHooks` is outside the sparse checkout, so I describe its behavior from its call sites in `python_saved_variable_hooks.cpp` and `torch/csrc/autograd/init.cpp`, not from its declaration.
- I did not measure the memory overhead of a `SavedVariable` in bytes.
- The exact interaction of saved tensor hooks with `retain_graph=True` and a second backward was not tested.
- The claim that `tensor_data()` shares storage without autograd metadata is from the Tensor API, not from a test in this clone.
