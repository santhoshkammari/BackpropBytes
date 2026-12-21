# 03. Recording the graph

> Scope: `tools/autograd/derivatives.yaml`, `tools/autograd/load_derivatives.py`, `tools/autograd/gen_variable_type.py`, `tools/autograd/gen_inplace_or_view_type.py`, `tools/autograd/gen_autograd_functions.py`, `torch/csrc/autograd/VariableTypeUtils.h`, `torch/csrc/autograd/VariableTypeManual.cpp`, `torch/csrc/autograd/grad_mode.h`, `c10/core/GradMode.h`, `c10/core/AutogradState.h`, `c10/core/InferenceMode.h`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    YAML["derivatives.yaml (695 entries)"] --> LOAD["load_derivatives.py"]
    LOAD --> GEN["gen_variable_type.py"]
    GEN --> VT["VariableType_0..9.cpp (10 shards)"]
    VT --> REG["TORCH_LIBRARY_IMPL(aten, Autograd, m)"]
    REG --> DISP["Dispatcher"]
    IV["gen_inplace_or_view_type.py"] --> REG2["TORCH_LIBRARY_IMPL(aten, ADInplaceOrView, m)"]
    REG2 --> DISP
    CALL["x.add_(y)"] --> DISP
    DISP --> AW["Autograd kernel: check, build grad_fn, save"]
    AW --> IVK["ADInplaceOrView kernel: bump version or as_view"]
    IVK --> BE["CPU / CUDA kernel"]
    AW --> HIST["set_history / rebase_history"]
```

Every differentiable operator gets two generated kernels: an `Autograd` kernel that records the backward node, and an `ADInplaceOrView` kernel that handles version counters and view metadata. Both are generated from the operator schema, and the backward formulas come from one YAML file.

## What this part does

Section 02 described the graph data structures. This part describes who fills them in.

The forward pass of a differentiable op does four things:

1. Decide whether a gradient is needed at all (`requires_grad` and grad mode).
2. Check that an in-place write is legal.
3. Create a backward `Node`, wiring its `next_edges` to the gradient edges of the inputs.
4. Save the tensors that the backward formula will need, and attach the node to the output.

None of this is written by hand for each operator. PyTorch derives it from two sources:

- the operator schema (`aten/src/ATen/native/native_functions.yaml`), which gives argument names and types;
- `tools/autograd/derivatives.yaml`, which gives the gradient formula for each differentiable input.

A code generator (`gen_variable_type.py`) reads both and writes C++ wrappers. The wrappers are compiled into the `Autograd` dispatch key. A second generator (`gen_inplace_or_view_type.py`) writes the `ADInplaceOrView` kernels.

The output of this part is the mechanism that turns a plain arithmetic call into a graph node. Without it there is no graph to run.

## File map

| Path | One line |
| - | - |
| `tools/autograd/derivatives.yaml` | The 695 gradient formulas, one entry per operator overload |
| `tools/autograd/load_derivatives.py` | Parses the YAML into `DifferentiabilityInfo` objects |
| `tools/autograd/gen_variable_type.py` | Emits the `Autograd` wrapper for each op |
| `tools/autograd/gen_inplace_or_view_type.py` | Emits the `ADInplaceOrView` wrapper for each op |
| `tools/autograd/gen_autograd_functions.py` | Emits the backward `Node` classes (`SinBackward0`, ...) |
| `tools/autograd/gen_autograd.py` | Drives all generators and writes the output files |
| `torch/csrc/autograd/VariableTypeUtils.h` | Runtime helpers: `set_history`, `rebase_history`, `check_inplace`, `wrap_outputs` |
| `torch/csrc/autograd/VariableTypeManual.cpp` | Hand-written autograd kernels for ops that codegen cannot cover |
| `torch/csrc/autograd/grad_mode.h` | `torch::autograd::GradMode` alias for `at::GradMode` |
| `c10/core/GradMode.h` | `GradMode`, `AutoGradMode`, `NoGradGuard`, `AutoFwGradMode` |
| `c10/core/AutogradState.h` | Thread-local flags: grad mode, inference mode, forward grad mode, multithreading |
| `c10/core/InferenceMode.h` | `InferenceMode` guard: changes dispatch keys and TLS flags |
| `torch/csrc/autograd/autograd_not_implemented_fallback.cpp` | Fallback kernel that raises "not implemented" for missing derivatives |

## How it works, step by step

### Two dispatch keys, two jobs

Autograd is implemented as a layer of dispatch keys above the backend kernels. For each operator, the dispatcher can find:

- an **Autograd** kernel, which builds the graph node;
- an **ADInplaceOrView** kernel, which handles mutation and views;
- the real **backend** kernel (CPU, CUDA, ...), which does the math.

`Autograd` is an alias key. It maps to the per-backend autograd keys (`AutogradCPU`, `AutogradCUDA`, `AutogradOther`, `AutogradNestedTensor`, ...). `AutogradFunctionality` is the backend-independent part. `c10::autograd_dispatch_keyset` is the set of these keys, and it deliberately contains no backend bits (see the note in `DispatchKeySet.h`).

Priority matters. `Autograd` sits above `ADInplaceOrView`, which sits above the backend. So a call goes Autograd first, then ADInplaceOrView, then the backend. The generated Autograd wrapper redispatches below itself:

- functional ops use `at::AutoDispatchBelowADInplaceOrView guard`, because they do not need the view/in-place kernel;
- view and in-place ops use `at::AutoDispatchBelowAutograd guard`, so the ADInplaceOrView kernel still runs.

That is the reason the version counter is bumped before `rebase_history` in an in-place wrapper: the bump happens inside the nested ADInplaceOrView call, which the wrapper makes before it sets history.

The path of one call, key by key:

```mermaid
sequenceDiagram
    participant D as Dispatcher
    participant A as Autograd kernel (generated)
    participant V as ADInplaceOrView kernel (generated)
    participant B as Backend kernel (CPU/CUDA)
    D->>A: keyset includes Autograd
    A->>A: compute_requires_grad, build grad_fn
    alt functional op
        A->>B: AutoDispatchBelowADInplaceOrView + redispatch
    else view or in-place op
        A->>V: AutoDispatchBelowAutograd + redispatch
        V->>V: increment_version / as_view
        V->>B: redispatch below ADInplaceOrView
        V-->>A: result with view or version info
    end
    B-->>A: raw output
    A->>A: wrap_outputs, set_history
    A-->>D: output with grad_fn
```

### Grad mode is thread-local state

Whether an op records anything is controlled by `c10::GradMode`. Its storage is one thread-local `AutogradState` in `c10/core/AutogradState.cpp`:

```cpp
constinit thread_local AutogradState autograd_state_tls = AutogradState(
    /* grad_mode */ true,
    /* inference_mode */ false,
    /* fw_grad_mode */ true,
    /* multithreading_enabled */ true);
```

`AutogradState` packs six bit-fields: `grad_mode_`, `inference_mode_`, `fw_grad_mode_`, `multithreading_enabled_`, `view_replay_enabled_` and `grad_layout_enforcement_enabled_`.

The guards are RAII objects:

| Guard | Header | Effect |
| - | - | - |
| `AutoGradMode(bool)` | `c10/core/GradMode.h` | Saves and sets `grad_mode_` |
| `NoGradGuard` | `c10/core/GradMode.h` | `AutoGradMode(false)` |
| `AutoFwGradMode(bool)` | `c10/core/GradMode.h` | Saves and sets `fw_grad_mode_` |
| `InferenceMode(bool)` | `c10/core/InferenceMode.h` | Sets grad mode off, inference mode on, forward grad off, multithreading off, and rewrites the dispatch keyset |

`torch.autograd.grad_mode` in Python exposes `torch.no_grad`, `torch.enable_grad`, `torch.set_grad_enabled` and `torch.inference_mode`. Each is just a thin wrapper around these C++ guards.

The first place grad mode is read during recording is `compute_requires_grad` in `torch/csrc/autograd/functions/utils.h`:

```cpp
template <typename... Args>
inline bool compute_requires_grad(Args&&... args) {
  if (!GradMode::is_enabled()) {
    return false;
  }
  return ComputeRequiresGrad().apply(std::forward<Args>(args)...).out;
}
```

So in `no_grad`, no op can create a `grad_fn`, even if its inputs require grad.

### derivatives.yaml is the source of truth

Each entry names one operator overload and gives a formula per differentiable input:

```yaml
- name: mul.Tensor(Tensor self, Tensor other) -> Tensor
  self: mul_tensor_backward(grad, other, self.scalar_type())
  other: mul_tensor_backward(grad, self, other.scalar_type())
  result: other_t * self_p + self_t * other_p
```

The keys mean:

| Key | Meaning |
| - | - |
| `name` | Operator schema: name, overload, argument names and types, return types |
| `<input name>` | Gradient formula for that input; `grad` is the output gradient |
| `grads[i]` / `grad_<name>` | Output gradients when there are several differentiable outputs |
| `result` | Forward-mode (JVP) formula, in terms of primal `_p` and tangent `_t` |
| `dispatch` | Optional per-autograd-key override (`Default`, `AutogradNestedTensor`, ...) |
| `output_differentiability` | Booleans: which outputs can carry a gradient |
| `non_differentiable` | Marks an argument as never differentiable |

The file header spells out the vocabulary. An **output gradient** is the gradient of a forward output, and it is the input of a backward node. An **input gradient** is the output of the backward node. `grad` is `grads[0]`. All formulas compute a vector-Jacobian product.

If an operator has no entry, it is not differentiable through this path. If its backward is missing, the entry says `not_implemented("name")`, and the generated node throws a standard error when run.

The formulas are C++ expressions. They can call helpers from `torch/csrc/autograd/FunctionsManual.cpp`, such as `mul_tensor_backward`, `sum_backward` or `slice_backward_wrapper`. That file is hand-written. The YAML only chooses which helper to call and with what arguments.

### From YAML to a wrapper

`load_derivatives.py` parses each entry into a `DifferentiabilityInfo`: the native function, the per-key derivatives, the saved inputs and outputs, and the flags. `gen_variable_type.py` then emits one function per op and per autograd key.

The main entry is `emit_body`, which builds the wrapper line by line. The order is the important part:

1. **Unpack arguments.** `unpack_args` converts optional tensors and tensor lists into plain C++ references, and records which ones can be undefined.
2. **`compute_requires_grad`** over the differentiable inputs. This short-circuits the whole recording block when grad mode is off or no input requires grad.
3. **Forward AD setup.** `emit_any_has_forward_grad` checks for tangents, and `emit_fw_derivatives` computes the JVP formula when a tangent exists.
4. **`check_inplace`.** For in-place ops only.
5. **`setup_derivative`.** Build the `next_edges` list with `collect_next_edges`, and construct `grad_fn` (for example `std::make_shared<MulBackward0>(next_edges...)`) when `_any_requires_grad`.
6. **The call.** `emit_call` redispatches to the backend with the right guard, wraps raw outputs with `wrap_outputs`, and keeps temporary outputs for history.
7. **History.** `emit_history` calls `set_history` or `rebase_history`.
8. **Save outputs and fire hooks.** Saved *inputs* were already stored on the node during step 5; saved *outputs* are stored here, after forward AD has run.
9. **Return.** `get_return_value` returns the wrapped outputs.

A simplified wrapper for `mul`:

```cpp
at::Tensor mul_Tensor(c10::DispatchKeySet ks, const at::Tensor& self, const at::Tensor& other) {
  auto& self_ = unpack(self, "self", 0);
  auto& other_ = unpack(other, "other", 1);
  bool _any_requires_grad = compute_requires_grad(self, other);
  std::shared_ptr<MulBackward0> grad_fn;
  if (_any_requires_grad) {
    grad_fn = std::make_shared<MulBackward0>();
    grad_fn->set_next_edges(collect_next_edges(self, other));
  }
  at::Tensor _tmp;
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    _tmp = at::_ops::mul_Tensor::redispatch(ks & at::after_Autograd_keyset, self_, other_);
  }
  auto result = wrap_outputs(self, other, {_tmp}, grad_fn);
  if (grad_fn) {
    set_history(flatten_tensor_args(result), grad_fn);
  }
  return result;
}
```

This is close to the generated text, but simplified: the real wrapper handles forward AD, optional arguments and tensor lists.

### requires_grad, in-place checks and saved inputs

`compute_requires_grad` returns true when grad mode is on and at least one input has `requires_grad()` true. Section 01 showed that `requires_grad()` is `requires_grad_ || grad_fn_`, so non-leaf results also trigger recording.

`check_inplace(tensor, requires_grad)` is called only when the op modifies its arguments. `can_mutate_inplace` returns one of four results:

| Result | Meaning | Action |
| - | - | - |
| `success` | Nothing to check | Continue |
| `non_default_backward_view` | View made under `no_grad`, `inference_mode`, or multi-output | `handle_view_on_rebase` warns or errors |
| `view_of_leaf` | View of a leaf that requires grad | Throw: "a view of a leaf Variable that requires grad is being used in an in-place operation" |
| `is_leaf` | Leaf that requires grad | Throw: "a leaf Variable that requires grad is being used in an in-place operation" |

When a node has saved inputs, `save_variables` writes them into the node. A saved tensor is not a plain copy. It is a `SavedVariable` (section 04), which records the version counter and can be packed and unpacked.

### set_history and rebase_history

Both helpers live in `VariableTypeUtils.h`.

`set_history(variable, grad_fn)` does:

1. Assert that `grad_fn` is not null.
2. Assert that the dtype is differentiable (`isDifferentiableType`).
3. Ask the node for an input slot with `grad_fn->add_input_metadata(variable)`.
4. Call `impl::set_gradient_edge(variable, {grad_fn, output_nr})`.

`rebase_history` is for in-place ops on tensors that may be views. It returns the node that ends up attached as history. If the tensor is a differentiable view, it wraps the new node in a `CopySlices` node, so the slice assignment is replayed in reverse. It then updates the base tensor's gradient edge and rebuilds the view's cached `grad_fn`. The wrapper captures the returned node so that node-creation hooks fire on the composed node, not the inner one.

### The backward classes are generated too

`gen_autograd_functions.py` reads the same YAML and writes `torch/csrc/autograd/generated/Functions.cpp` and `Functions.h`. For each differentiable op it emits a class such as `MulBackward0`:

```cpp
struct MulBackward0 : public Node {
  variable_list apply(variable_list&& grads) override;
  void release_variables() override;
  std::shared_ptr<SavedVariable> other_;
  c10::ScalarType self_scalar_type;
};
```

The `apply` body:

1. Unpacks `grads[0]` into `grad`.
2. Checks it is defined.
3. Calls `SavedVariable::unpack` for each saved input or output.
4. Evaluates the formula from the YAML, for example `mul_tensor_backward(grad, other, self_scalar_type)`.
5. Returns the gradients in input order, with `std::nullopt` where an input is not differentiable.

`release_variables()` resets the saved variables. The engine calls it after `apply` when `keep_graph` is false.

### Views and ADInplaceOrView

`gen_inplace_or_view_type.py` generates the lower kernel. Its body is short:

- **In-place ops:** `at::AutoDispatchBelowADInplaceOrView guard; at::_ops::<op>::redispatch(ks & at::after_ADInplaceOrView_keyset, args...); increment_version(result);`
- **Views:** the same redispatch, then `as_view(base, output, /*is_bw_differentiable=*/true, /*is_fw_differentiable=*/true, view_func, rev_view_func, creation_meta)`.

`as_view` fills in `DifferentiableViewMeta` (section 01): the base, the view function, the reverse view function and the creation meta. `creation_meta` depends on the current mode:

```cpp
InferenceMode::is_enabled() ? CreationMeta::INFERENCE_MODE
  : (at::GradMode::is_enabled() ? CreationMeta::DEFAULT : CreationMeta::NO_GRAD_MODE)
```

A view created in `no_grad` is marked `NO_GRAD_MODE`. If it is later mutated while grad mode is on, autograd warns or errors, because the result would be ambiguous.

For in-place ops, `increment_version` bumps the shared version counter. This is the check that later makes `SavedVariable` unpacking fail with "one of the variables needed for gradient computation has been modified by an inplace operation".

### Manual kernels and the fallback

Some operators cannot use the standard formula path. `MANUAL_AUTOGRAD` lists them, and their kernels are written by hand in `VariableTypeManual.cpp`. Examples are ops that construct tensors (`to`, `copy_`), ops with custom view logic (`_fw_primal`, `lift_fresh`), and ops that need special handling of `requires_grad`.

If an operator has an Autograd kernel slot but no generated or manual implementation, `autograd_not_implemented_fallback.cpp` provides one. It checks whether any input requires grad, runs the op with autograd disabled, and throws `NotImplementedError` if a gradient would have been needed. This gives a clean error instead of silently dropping the gradient.

### What is not recorded

Several things deliberately do not create graph nodes:

- Ops under `no_grad` or `inference_mode`.
- Integer and boolean tensors, because `isDifferentiableType` is false.
- Ops whose outputs are marked non-differentiable in the YAML.
- Detached tensors (`tensor.detach()` shares storage but has no `grad_fn`).
- Tensors created inside `torch.compile`'s graphs (section 14 handles that path).

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `AutogradState` | `c10/core/AutogradState.h` | `grad_mode_`, `inference_mode_`, `fw_grad_mode_`, `multithreading_enabled_`, `view_replay_enabled_`, `grad_layout_enforcement_enabled_` | One thread-local record of all autograd flags |
| `GradMode` | `c10/core/GradMode.h` | static `is_enabled`, `set_enabled` | Reads and writes `grad_mode_` |
| `DifferentiabilityInfo` | `tools/autograd/load_derivatives.py` | `func`, `derivatives`, `saved_inputs`, `saved_outputs`, `all_saved_inputs` | Parsed YAML entry |
| `SavedAttribute` | same | `name`, `type` | One saved input or output |
| `NativeFunctionWithDifferentiabilityInfo` | same | native function + info | One op ready for codegen |
| `can_mutate_inplace_result` | `VariableTypeUtils.h` | enum of four cases | Why an in-place write is allowed or not |
| `Error` / `NotImplemented` / `DelayedError` | `functions/basic_ops.h` | message | Nodes for unsupported or special backward paths |

## Pseudocode

```python
# simplified view of the codegen in gen_variable_type.py

def emit_body(fn, info):
    body = unpack_args(fn)                      # self_, other_, ...
    body += emit_any_requires_grad()            # bool _any_requires_grad = compute_requires_grad(...)
    body += emit_any_has_forward_grad()         # forward AD condition
    body += emit_check_inplace()                # check_inplace(self_, _any_requires_grad)
    body += setup_derivative(differentiable_inputs)
    #   std::shared_ptr<MulBackward0> grad_fn;
    #   if (_any_requires_grad) {
    #     grad_fn = std::make_shared<MulBackward0>();
    #     grad_fn->set_next_edges(collect_next_edges(self, other));
    #   }
    body += emit_call(fn)                      # redispatch + wrap_outputs
    if requires_derivative:
        body += emit_history()                 # set_history / rebase_history
        body += emit_fw_derivatives()           # forward AD formula
        body += emit_save_outputs()            # save outputs on the node
        body += emit_fire_creation_hooks()      # node creation hooks
    body += return_value(fn)
    return body
```

```python
# simplified runtime path of one in-place op, x.add_(y)

def add_(x, y):
    # 1. Autograd kernel
    if compute_requires_grad(x, y):
        check_inplace(x, True)
        grad_fn = AddBackward0(next_edges=[gradient_edge(x), gradient_edge(y)])
    # 2. nested call, guard = AutoDispatchBelowAutograd
    result = redispatch_below_autograd(add_, x, y)
    #   2a. ADInplaceOrView kernel
    #       increment_version(x)
    #   2b. backend kernel
    #       x.storage += y
    # 3. back in the Autograd kernel
    rebase_history(result, grad_fn)
    return result
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `torch.no_grad()` / `torch.enable_grad()` | Python `grad_mode.py` | Sets `grad_mode_` for the thread |
| `torch.set_grad_enabled(bool)` | Python `grad_mode.py` | Same, as a function |
| `torch.inference_mode()` | Python `grad_mode.py` | Sets inference mode and removes autograd keys |
| `torch.set_multithreading_enabled(bool)` | Python `grad_mode.py` | Sets `multithreading_enabled_` |
| `TORCH_AUTOGRAD_SHUTDOWN_WAIT_LIMIT` | `engine.cpp` | Seconds the engine waits for workers at shutdown |
| `output_differentiability` | `derivatives.yaml` | Marks outputs as non-differentiable |
| `non_differentiable` | `derivatives.yaml` | Marks an input as never differentiable |
| `dispatch:` | `derivatives.yaml` | Registers a formula for one autograd key only |

## How it connects

- Section 01 provides `gradient_edge`, `set_gradient_edge`, `materialize_autograd_meta` and the view metadata that `as_view` fills.
- Section 02 provides `Node`, `Edge`, `collect_next_edges` and the `GraphRoot` used by the engine.
- Section 04 explains `SavedVariable`, which `save_variables` creates.
- Section 05 runs the nodes that this part records.
- Section 06 is the `AccumulateGrad` node that leaf edges point to.
- Section 07 wraps these generated kernels for Python and custom `Function`s.
- Section 09 covers grad mode and inference mode in more detail.
- Section 10 covers the forward AD code that this same wrapper emits.
- Section 12 re-captures these ops as a functional graph with `make_fx`.

## Not confirmed

- The exact line count and shard assignment of the generated `VariableType_*.cpp` files depend on the build; I read the generator, not a built output.
- The statement that `Autograd` always dispatches before `ADInplaceOrView` is based on the `DispatchKey` enum order and the redispatch guards, not on a runtime trace.
- I did not verify every entry of `MANUAL_AUTOGRAD`; I checked only the list and a few example kernels in `VariableTypeManual.cpp`.
- The exact error text for view-on-rebase warnings is in `handle_view_on_rebase`, which I read only partially.
