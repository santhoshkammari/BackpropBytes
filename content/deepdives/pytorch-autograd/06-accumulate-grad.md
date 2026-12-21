# 06. AccumulateGrad: the leaf sink

> Scope: `torch/csrc/autograd/functions/accumulate_grad.h`, `accumulate_grad.cpp`, `torch/csrc/autograd/utils/grad_layout_contract.h`, plus the `.grad` accessors in `torch/csrc/autograd/variable.h` / `autograd_meta.cpp`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    E["Edge from a consumer"] --> AG["AccumulateGrad (one per leaf)"]
    AG --> A["apply(grads)"]
    A --> C1{"variable.grad_fn() is null?"}
    C1 -->|no| ERR["Throw: leaf moved into graph interior"]
    C1 -->|yes| G["variable_grad = variable.mutable_grad()"]
    G --> CASES{"variable_grad defined?"}
    CASES -->|no| C1A["Case 1: steal, clone or copy new_grad"]
    CASES -->|yes, grad mode off| C2["Case 2: add in place if possible"]
    CASES -->|yes, grad mode on| C3["Case 3: add out of place"]
    C1A --> UPDATE["update_grad(tensor)"]
    C2 --> UPDATE
    C3 --> UPDATE
    UPDATE --> PH["post-accumulate-grad hook"]
    PH --> RET["return empty list"]
```

Every path in a backward graph ends in one of these nodes. It has no outputs. Its only job is to write the incoming gradient into a leaf tensor's `.grad`.

## What this part does

Section 05's engine delivers gradients along edges. The last edge on any path from the loss to a leaf points at `AccumulateGrad`. The engine runs it like any other node, but `apply` does not compute a new gradient. It updates `leaf.grad`.

Why a node at all? Because a leaf can be used many times in one forward pass. Each use contributes a gradient, and something must sum them. `AccumulateGrad` is that something. It is also the place where user hooks see the final leaf gradient, and the place where the layout of `.grad` is chosen for the optimizer.

The inputs are the summed gradient for this leaf. The output is an empty `variable_list`. The side effect is the update of `.grad`.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/functions/accumulate_grad.h` | `AccumulateGrad` class and the long `accumulateGrad` template |
| `torch/csrc/autograd/functions/accumulate_grad.cpp` | `apply`, `compiled_args`, `apply_with_saved`, the functional variant |
| `torch/csrc/autograd/utils/grad_layout_contract.h` | `obeys_layout_contract`, `clone_obey_contract` |
| `torch/csrc/autograd/variable.h` | `mutable_grad`, `grad` accessors |
| `torch/csrc/autograd/autograd_meta.cpp` | `set_grad` and dtype/shape checks |
| `torch/csrc/autograd/node.h` | The `mutex_` used for thread safety |

## How it works, step by step

### Creation and lifetime

`grad_accumulator(leaf)` in `variable.cpp` creates the node lazily and stores it as a **weak** pointer in `AutogradMeta::grad_accumulator_` (section 01). The weak pointer avoids a cycle: the tensor must not keep its accumulator alive forever, and the accumulator holds the tensor.

During a backward pass the engine holds a strong reference in the `NodeTask`, so the node stays alive while it runs. After the pass it can be destroyed even though the leaf is still alive.

That lifetime rule explains a detail in the header:

```cpp
std::vector<std::unique_ptr<FunctionPreHook>>& tensor_pre_hooks() noexcept override {
  // AccumulateGrad is only a weak ref from the Tensor, so it can be
  // destroyed even though the Tensor is still alive. Read the hooks lazily.
  return impl::hooks(variable);
}
```

Hooks are stored on the tensor's `AutogradMeta`, not on the node, because the node is not guaranteed to outlive the tensor.

### apply

The code is short:

```cpp
auto AccumulateGrad::apply(variable_list&& grads) -> variable_list {
  TORCH_CHECK(!variable.grad_fn(), "leaf variable has been moved into the graph interior");
  at::Tensor& variable_grad = variable.mutable_grad();
  AccumulateGrad_apply_impl(
      std::move(grads),
      variable,
      variable_grad,
      1 + !post_hooks().empty(),
      [&variable_grad](at::Tensor&& grad_update) {
        variable_grad = std::move(grad_update);
      },
      &mutex_);
  auto& hook = tensor_post_acc_grad_hooks();
  if (hook != nullptr) {
    (*hook)(variable);
  }
  return variable_list();
}
```

The helper `AccumulateGrad_apply_impl` adds three guards:

- `check_input_variables("AccumulateGrad", grads, 1, 0)` requires exactly one input, and allows it to be undefined.
- If `grads[0]` is undefined, return. An undefined gradient means "no contribution", for example a zero gradient that was not materialized.
- If `variable.requires_grad()` is false, return. This can happen if the user called `detach_()` after the graph was built.

Then it moves the gradient (no refcount bump), takes the node mutex, and calls `accumulateGrad`.

The mutex is part of the `Node` base class. The comment says it protects the shared leaf from concurrent updates. On a multithreaded backward, two `AccumulateGrad` tasks for the same leaf cannot run at once. Hooks are called outside the lock, so the user is responsible for their own thread safety.

### The gradient layout contract

Before the cases, the contract:

- If the parameter is non-overlapping and dense, `.grad` should have the same strides as the parameter.
- Otherwise `.grad` should be row-major contiguous.

Why? Optimizer kernels and `c10d::Reducer` read the parameter and its gradient together. Matching layouts avoids extra copies and improves memory coalescing.

`utils::obeys_layout_contract(grad, param)` checks the rule. `utils::clone_obey_contract(grad, param)` produces a tensor that obeys it. When the contract does not hold, `CHECK_RESULT` warns once if `grad_layout_enforcement_enabled_` is set in `AutogradState`. It is a warning, not an error: the penalty is performance, not wrong numbers.

The decision tree that follows:

```mermaid
flowchart TD
    A["grads[0] defined and variable.requires_grad?"] -->|"no"| Z["return: nothing to do"]
    A -->|"yes"| B{"variable.grad defined?"}
    B -->|"no"| C{"dense, stealable, contract ok, grad mode off?"}
    C -->|"yes"| C1["steal: .grad = grad.detach()"]
    C -->|"no"| C2["clone or rebuild: sparse, mkldnn, nested, layout"]
    B -->|"yes"| D{"grad mode on? (create_graph)"}
    D -->|"no"| E{"sparse grad + dense new, or vmap-incompatible?"}
    E -->|"no"| E1["in-place: .grad += new_grad (DDP relies on this)"]
    E -->|"yes"| E2["out of place: .grad = new_grad + .grad"]
    D -->|"yes"| F["out of place: .grad = .grad + new_grad (keeps the old tensor alive)"]
    C1 --> H["tensor post-accumulate-grad hook"]
    C2 --> H
    E1 --> H
    E2 --> H
    F --> H
```

### Case 1: no existing gradient

`variable_grad` is undefined. The node must install the first gradient. There are several sub-cases.

**Case 1.1: stealable dense gradient.** The conditions are:

- grad mode is off (first-order backward only);
- the gradient is dense, not sparse;
- `impl::is_tensor_stealable(new_grad, expected_refs + cached)` says nobody else holds a reference;
- the parameter is not a special layout case;
- the gradient already obeys the layout contract, or enforcement is off.

Then `update_grad(new_grad.detach())` stores the gradient tensor itself. No copy. This is the fast path that most first-order training hits.

**Case 1.2: stealable sparse gradient.** A sparse tensor cannot be detached, because detach would change metadata. The code builds a shallow copy with `_sparse_coo_tensor_unsafe(indices, values, sizes, options)`. The indices and values must be contiguous and uniquely owned.

**Case 1.3: sparse or nested gradient.** Clone it.

**Case 1.4: MKLDNN gradient.** Clone it, because MKLDNN tensors are opaque.

**Case 1.5: everything else.** `clone_obey_contract(new_grad, variable)`: a deep copy with the layout the optimizer wants.

### Case 2: existing gradient, grad mode off

This is the normal path for a second contribution to the same leaf, or for a second backward on a retained graph.

- **Case 2.1:** `variable_grad` is sparse and `new_grad` is dense. Their sum is dense, and a tensor cannot change its internal type in place, so the result is computed out of place: `new_grad + variable_grad`.
- **Case 2.2:** the two tensors are not vmap-compatible for in-place ops. Add out of place.
- **Case 2.3:** otherwise `variable_grad += new_grad`. This keeps the same tensor object.

The in-place update matters for distributed training. DDP registers an allreduce post-hook and relies on the gradient being mutated in place to save peak memory. Out-of-place would still be correct, but it would keep an extra copy alive.

### Case 3: existing gradient, grad mode on

Grad mode is on during backward when `create_graph=True`, that is, when the user wants to differentiate the backward pass itself. Then `variable_grad += new_grad` would be recorded as an operation with its own `grad_fn`, and overwriting `.grad` would break the double-backward graph.

So the code computes `result = variable_grad + new_grad` out of place and calls `update_grad(result)`. The old gradient tensor stays alive because the graph still references it.

This is the reason `backward(create_graph=True)` has a warning about reference cycles: parameter → `.grad` → graph → parameter.

### num_expected_refs

`is_tensor_stealable(t, refs)` is a refcount test. If the only references are the ones the engine knows about, the gradient can be reused instead of copied.

`apply` passes `1 + !post_hooks().empty()`. The `1` is the local `new_grad`. The extra one is for `call_function` in `engine.cpp`, which copies the input list when post-hooks exist. The comment in `engine.cpp` and the comment in `accumulate_grad.cpp` reference each other: this is a silent coupling between two files.

### Post-accumulate-grad hooks

After the update, `tensor_post_acc_grad_hooks()` is called with the variable. This is `tensor.register_post_accumulate_grad_hook(fn)`. The hook runs after `.grad` is written. DDP uses post-hooks on the node, which run after `apply` in the engine; this tensor-level hook is a user API.

### Compiled autograd support

`AccumulateGrad` also implements the compiled-autograd interface (section 14):

- `compiled_args(args)` collects the variable, its current grad, the grad-mode flag and the post-hook state.
- `apply_with_saved(grads, saved)` swaps the real tensors for graph inputs, calls a functional version of accumulation, and swaps back.

The functional version is `AccumulateGrad_apply_functional_no_hooks_ivalue`. Instead of mutating `.grad`, it returns the new gradient as an output. That makes the node traceable: a compiled graph cannot have hidden mutation of a captured tensor. The code binds this function into the Python compiler interface with `bind_function`.

### release_resources

`AccumulateGrad::release_resources` resets `variable` and then calls the base. After a backward pass, the node drops its tensor. The weak pointer from the tensor is now empty, and a later `grad_accumulator()` call will create a fresh node if needed.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `AccumulateGrad` | `accumulate_grad.h` | `Variable variable` | The sink node for one leaf |
| `Node` | `node.h` | `mutex_`, hooks, sequence number | Base class; provides the lock |
| `AutogradMeta` | `variable.h` | `grad_`, `grad_accumulator_` | Stores `.grad` and the weak accumulator |
| `grad_layout_contract` | `utils/grad_layout_contract.h` | free functions | Decides `.grad` strides |

## Pseudocode

```python
# simplified from accumulate_grad.h/.cpp

def accumulate_grad(variable, variable_grad, new_grad, expected_refs, update_grad):
    if not variable_grad.defined():
        if (not grad_mode_enabled()
                and dense(new_grad)
                and stealable(new_grad, expected_refs)
                and obeys_layout_contract(new_grad, variable)):
            update_grad(new_grad.detach())          # Case 1.1, no copy
        elif sparse(new_grad) and stealable(new_grad, expected_refs):
            update_grad(shallow_sparse_copy(new_grad))  # Case 1.2
        elif sparse(new_grad) or nested(new_grad) or mkldnn(new_grad):
            update_grad(new_grad.clone())           # Cases 1.3, 1.4
        else:
            update_grad(clone_obey_contract(new_grad, variable))  # Case 1.5
    elif not grad_mode_enabled():
        if sparse(variable_grad) and not sparse(new_grad):
            update_grad(new_grad + variable_grad)   # Case 2.1
        elif not vmap_compatible(variable_grad, new_grad):
            update_grad(variable_grad + new_grad)   # Case 2.2
        else:
            variable_grad += new_grad               # Case 2.3, in place
    else:
        update_grad(variable_grad + new_grad)       # Case 3, for double backward

def apply(self, grads):
    assert not self.variable.grad_fn()
    if not grads[0].defined() or not self.variable.requires_grad():
        return []
    with self.mutex:
        accumulate_grad(self.variable, self.variable.mutable_grad(), grads[0],
                        1 + bool(self.post_hooks()), self.set_grad)
    if self.tensor_post_acc_grad_hook:
        self.tensor_post_acc_grad_hook(self.variable)
    return []
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `leaf.grad` | Tensor attribute | Read or written directly; `None` until first accumulation |
| `leaf.register_post_accumulate_grad_hook(fn)` | Python | Runs after `.grad` is updated |
| `grad_fn.register_hook(fn)` | Python | Runs as a node post-hook, after `apply` |
| `torch.autograd.set_grad_enabled(True)` | Python | Forces Case 3 during backward |
| `create_graph=True` | `backward` / `grad` | Same effect for one call |
| grad layout enforcement | `AutogradState` | Turns the layout warning on or off |

## How it connects

- Section 01 creates and caches the node through `grad_accumulator`, and owns `.grad`.
- Section 02 defines the `Node` base and the post-hook API.
- Section 05 schedules the node. Its `sequence_nr` is `UINT64_MAX`, so it runs first when possible.
- Section 04 does not apply: `AccumulateGrad` saves no tensors.
- Section 07 exposes `.grad` and the hooks to Python.
- Section 12 and 14 see a functional version of this node when the backward is captured or compiled.

## Not confirmed

- I did not benchmark the steal path. The performance claims come from the comments, not from measurements.
- The exact refcount arithmetic (`num_expected_refs`) was not tested; I read it from the two comments.
- I did not read `grad_layout_contract.h` in full, only its role and call sites.
- The MKLDNN and nested-tensor branches were read but not exercised.
