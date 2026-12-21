# 01. Tensor and AutogradMeta

> Scope: `torch/csrc/autograd/variable.h`, `torch/csrc/autograd/variable.cpp`, `torch/csrc/autograd/autograd_meta.cpp`, `torch/csrc/autograd/python_variable.h`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    PY["Python object THPVariable"] --> T["at::Tensor (handle)"]
    T --> TI["TensorImpl"]
    TI --> AM["AutogradMeta (optional)"]
    TI --> VC["VariableVersion (version counter)"]
    TI --> KS["DispatchKeySet"]
    TI --> PYSLOT["PyObjectSlot (Python wrapper)"]
    AM --> GF["grad_fn_ (intrusive_ptr Node)"]
    AM --> GA["grad_accumulator_ (weak Node)"]
    AM --> G["grad_ (Tensor)"]
    AM --> FW["fw_grad_ (ForwardGrad)"]
    AM --> HK["hooks_ / cpp_hooks_list_"]
    AM -. "subclass when tensor is a view" .-> DV["DifferentiableViewMeta"]
    DV --> VI["ViewInfo: base_, view_fn_, rev_view_fn_"]
    DV --> CM["creation_meta_, attr_version_"]
    GF --> EDGE["Edge: Node + input_nr"]
```

A Tensor is a small handle. The data and the autograd state live in a `TensorImpl`. `AutogradMeta` is the optional block of autograd fields attached to that impl. A leaf parameter uses `requires_grad_` and `grad_accumulator_`. An intermediate result uses `grad_fn_` and `output_nr_`. A view uses the subclass `DifferentiableViewMeta`, which also remembers the base tensor.

## What this part does

This part is the foundation that every other autograd section builds on. It answers one question: where does PyTorch keep the information needed to differentiate a tensor?

The answer is `AutogradMeta`, a struct that implements the interface `c10::AutogradMetaInterface`. The interface lives in c10, the low-level library that knows nothing about autograd. The concrete implementation lives in `torch::autograd`. This split lets `TensorImpl` in c10 hold a pointer to autograd state without depending on the autograd library.

The inputs to this part are the tensors created by every operator. The outputs are:

- A tensor that knows whether it needs a gradient (`requires_grad`).
- A tensor that knows which node produced it (`grad_fn`) and which output slot it is (`output_nr`).
- A leaf tensor that can find or create its `AccumulateGrad` node.
- A view tensor that knows its base tensor and how to rebuild the view.

The code also defines the version counter that in-place operations bump, and the Python wrapper that gives a tensor its Python identity.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/variable.h` | `AutogradMeta`, `DifferentiableViewMeta`, `ViewInfo`, `ViewFunc`, and the `impl::` free functions |
| `torch/csrc/autograd/variable.cpp` | Implementations: `materialize_autograd_meta`, `grad_accumulator`, `gradient_edge`, `rebase_history`, view handling |
| `torch/csrc/autograd/autograd_meta.cpp` | `set_requires_grad`, `set_grad`, `fw_grad`, version-counter checks, `grad_dtype` |
| `torch/csrc/autograd/python_variable.h` | `THPVariable`: the Python object that owns an `at::Tensor` |
| `torch/csrc/autograd/python_variable.cpp` | Constructor, attribute access, `requires_grad_`, `backward`, hook registration |
| `torch/csrc/autograd/variable_info.h` | `VariableInfo`: shape/dtype metadata used to materialize zero gradients |
| `torch/csrc/autograd/edge.h` | `Edge`: a `Node` pointer plus an input index |
| `c10/core/TensorImpl.h` | The storage of `autograd_meta_`, `version_counter_`, keyset and Python slot |
| `c10/core/AutogradMetaInterface.h` | The tiny interface c10 uses to call back into autograd |

## How it works, step by step

### The Tensor handle and the TensorImpl

`at::Tensor` is a handle. It holds an `intrusive_ptr` to a `TensorImpl`. Copies of a Tensor are cheap: they copy the pointer, not the data. The `TensorImpl` owns:

- the storage and the metadata (sizes, strides, dtype, device),
- a `DispatchKeySet`, which decides which kernels run,
- a `VariableVersion` for the version counter,
- a `PyObjectSlot`, which can hold the Python wrapper,
- an optional `std::unique_ptr<c10::AutogradMetaInterface> autograd_meta_`.

`autograd_meta_` is often null. A tensor that has never been touched by autograd does not pay for the block. `impl::materialize_autograd_meta(self)` creates it on demand. Its comment warns that this counts as a mutating operation and is not thread safe.

The header also defines:

```cpp
using Variable = at::Tensor;
```

This is the most important historical fact. In modern PyTorch, `Variable` and `Tensor` are the same type. Older documents talk about them as two classes. They are not.

### The fields of AutogradMeta

| Field | Type | Meaning |
| - | - | - |
| `name_` | `std::string` | Optional debug name |
| `grad_` | `Variable` | The gradient accumulated for a leaf |
| `grad_fn_` | `intrusive_ptr<Node>` | The node that produced this tensor |
| `grad_accumulator_` | `weak_intrusive_ptr<Node>` | Weak link to the leaf's `AccumulateGrad` |
| `fw_grad_` | `shared_ptr<ForwardGrad>` | Forward-mode tangents, one per level |
| `hooks_` | `vector<unique_ptr<FunctionPreHook>>` | Tensor pre-hooks, both C++ and Python |
| `cpp_hooks_list_` | `shared_ptr<hooks_list>` | Canonical list of C++ hooks |
| `post_acc_grad_hooks_` | `unique_ptr<PostAccumulateGradHook>` | Python hooks that run after `.grad` is updated |
| `requires_grad_` | `bool` | Set by the user on leaves |
| `retains_grad_` | `bool` | True when `retain_grad()` was called |
| `is_view_` | `bool` | Fast test for a differentiable view |
| `output_nr_` | `uint32_t` | Which output of `grad_fn_` this tensor is |
| `grad_dtype_` | `optional<ScalarType>` | Requested dtype of the gradient |
| `allow_grad_dtype_mismatch_` | `bool` | Bypass dtype checks in the engine |
| `mutex_` | `std::mutex` | Protects lazy fields such as `grad_fn_`, `grad_accumulator_`, `fw_grad_` |

The method `requires_grad()` is `requires_grad_ || grad_fn_`. This one line explains a common confusion. A non-leaf tensor automatically "requires grad" because it has a `grad_fn`, even though `requires_grad_` is false. The docs say that setting `requires_grad` only makes sense on leaves.

The method `set_requires_grad` checks that the dtype is differentiable. `isDifferentiableType(t)` is `isFloatingType(t) || isComplexType(t)`. An integer tensor can never require a gradient.

### Leaf tensors and gradient accumulators

A leaf is a tensor with no `grad_fn`. When a leaf with `requires_grad_ == true` is used in an operation, the engine needs a node that will receive its gradient. That node is `AccumulateGrad`.

`grad_accumulator(self)` does the following:

1. Read the meta. If there is none, return null.
2. Assert that `grad_fn_` is null, because only leaves may have an accumulator.
3. If `requires_grad_` is false, return null.
4. Try to lock `grad_accumulator_`. If it is alive, return it.
5. Otherwise create `c10::make_intrusive<AccumulateGrad>(self)`, store it weakly in the meta, and return it.

The weak pointer matters. The tensor must not keep its accumulator alive forever, and the accumulator must not keep the tensor alive in a cycle. The engine holds strong references while a backward pass uses the node.

`gradient_edge(self)` returns the canonical `Edge` for a tensor:

- if the tensor has a `grad_fn`, return `Edge(grad_fn, output_nr)`;
- otherwise return `Edge(grad_accumulator(self), 0)`.

`set_gradient_edge(self, edge)` writes `grad_fn_` and `output_nr_` directly. The comment stresses that it never sets the accumulator. Use `set_grad_accumulator` for that.

### Differentiable views

A view shares storage with a base tensor. Examples are `view`, `select`, `narrow`, `transpose`, `squeeze` and `expand`. Autograd must handle views carefully, because an in-place write to a view changes the base and can invalidate a saved tensor.

`DifferentiableViewMeta` adds:

- `backward_info_` and `forward_info_`: optional `ViewInfo` for reverse and forward AD. When they are equal, only `backward_info_` is stored and `shared_view_info_` is true.
- `attr_version_`: the version of the base when `grad_fn` was made. If the base changed, the cached `grad_fn` is stale and is rebuilt.
- `creation_meta_`: why the view was created (`DEFAULT`, `IN_CUSTOM_FUNCTION`, `MULTI_OUTPUT_NODE`, `NO_GRAD_MODE`, `INFERENCE_MODE`). This controls in-place checks later.
- `view_chain_override_`: a cached deterministic-algorithms override inherited from the parent view.

`ViewInfo` holds `base_`, an optional `view_fn_` (a `ViewFunc` that can reapply the view), and `rev_view_fn_` (the inverse). The comment in `variable.h` explains that `as_strided` is used by default to recover a view; `view_fn_` is stored only when `as_strided` cannot express the view.

The base and the view always share one version counter. This is how an in-place change to either side is seen by both.

### Version counters

Every normal tensor has a `VariableVersion`, a small atomic counter shared by all views of the same storage. In-place operations bump it. `SavedVariable` records the value at save time and checks it at unpack time.

Inference tensors are different. Inference mode turns off the version counter, because the whole point is to skip autograd bookkeeping. A tensor made in inference mode therefore cannot be saved for backward later. The docs put it plainly: tensors created in inference mode cannot be used in computations recorded by autograd after leaving inference mode.

### The Python wrapper

The Python class `torch.Tensor` is backed by `THPVariable`:

```cpp
struct THPVariable {
  PyObject_HEAD
  at::Tensor cdata;
  PyObject* backward_hooks = nullptr;
  PyObject* post_accumulate_grad_hooks = nullptr;
};
```

`cdata` is the C++ tensor. The two Python hook fields hold lists registered by `Tensor.register_hook` and `register_post_accumulate_grad_hook`. `THPVariable_Wrap` creates or reuses the Python object. The `PyObjectSlot` on the `TensorImpl` keeps the association, so two Python wrappers for the same impl are not created.

Python attributes such as `tensor.grad`, `tensor.grad_fn`, `tensor.requires_grad` and `tensor.is_leaf` are not separate state. They read through to `AutogradMeta`.

### In-place operations and views

In-place operations are the hardest case for this data structure. Suppose a user writes `base[1] = var`, or `view.copy_(var)`. The write changes storage that other tensors share, and it invalidates any `grad_fn` that was cached for a view.

The code handles this in `rebase_history(self, gradient_edge)`, called by the generated in-place wrappers after every in-place op:

1. Read the old `grad_fn` from the meta.
2. If `self` is a differentiable view with a backward view, wrap the new edge in a `CopySlices` node. `CopySlices` replays the slice assignment in reverse.
3. Set the base's gradient edge to that `CopySlices` node.
4. Trigger `self.grad_fn()` so the view's cached function is rebuilt.
5. Update the tensor hooks on the new node, so hooks registered on the old function are not lost or wrongly kept.

The `attr_version_` field makes step 4 cheap and correct. `grad_fn()` for a view compares `attr_version_` with the shared version counter. If the base was mutated, the cached function is stale and is rebuilt from `ViewInfo`.

`CreationMeta` records the context in which the view was made. A view made inside `no_grad` and then used in an in-place op in grad mode is ambiguous, so the code raises a warning or an error. A view made from a node with several differentiable outputs is `MULTI_OUTPUT_NODE`; the engine must not discard the user's `grad_fn` for it.

### The lifetime of one tensor

```mermaid
sequenceDiagram
    participant U as User code
    participant O as Operator kernel
    participant M as AutogradMeta
    participant E as Engine
    U->>O: x = torch.tensor(..., requires_grad=True)
    O->>M: materialize meta, set requires_grad_
    U->>O: y = x.sin()
    O->>M: read x.gradient_edge()
    O->>M: y.set_gradient_edge(SinBackward0)
    U->>E: y.backward()
    E->>M: walk grad_fn_ chain
    E->>M: AccumulateGrad writes x.grad_
    E->>M: release_variables() if keep_graph is false
```

### AutogradMeta and the engine

The engine never holds a Tensor's meta forever. `Node::release_variables()` frees saved tensors and `release_resources()` drops references after a backward pass when `keep_graph` is false. The `AutogradMeta` belongs to the TensorImpl and lives as long as the tensor.

## Key data structures

| Class | Header | Main fields | Role |
| - | - | - | - |
| `at::Tensor` | `ATen/core/Tensor.h` | `TensorImpl*` via intrusive_ptr | Cheap handle |
| `TensorImpl` | `c10/core/TensorImpl.h` | sizes, strides, storage, keyset, version counter, autograd meta, pyobj slot | Owns everything |
| `AutogradMeta` | `torch/csrc/autograd/variable.h` | `grad_`, `grad_fn_`, `grad_accumulator_`, `fw_grad_`, hooks, flags | Per-tensor autograd state |
| `DifferentiableViewMeta` | same | `backward_info_`, `forward_info_`, `attr_version_`, `creation_meta_` | View-specific state |
| `ViewInfo` | same | `base_`, `view_fn_`, `rev_view_fn_` | Rebuild a view |
| `ViewFunc` | same | virtual `operator()`, `get_symints`, `get_tensors` | Reapply a view |
| `Edge` | `torch/csrc/autograd/edge.h` | `intrusive_ptr<Node> function`, `uint32_t input_nr` | One input of a node |
| `THPVariable` | `torch/csrc/autograd/python_variable.h` | `at::Tensor cdata`, hook lists | Python identity |

## Pseudocode

```python
# simplified from variable.cpp

def materialize_autograd_meta(t):
    impl = t.tensor_impl()
    if impl.autograd_meta is None:
        impl.autograd_meta = AutogradMeta()
    return impl.autograd_meta

def grad_accumulator(t):
    meta = t.autograd_meta()           # may be None
    if meta is None: return None
    assert meta.grad_fn is None, "only leaves have accumulators"
    if not meta.requires_grad_: return None
    acc = meta.grad_accumulator.lock() # weak pointer
    if acc is not None: return acc
    acc = AccumulateGrad(t)
    meta.grad_accumulator = weak(acc)
    return acc

def gradient_edge(t):
    if t.grad_fn is not None:
        return Edge(t.grad_fn, t.output_nr)
    return Edge(grad_accumulator(t), 0)

def requires_grad(t):
    m = t.autograd_meta()
    return m is not None and (m.requires_grad_ or m.grad_fn is not None)
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `tensor.requires_grad_(bool)` | Python / `variable.cpp` | Sets `requires_grad_`; only allowed on leaves |
| `tensor.retain_grad()` | Python / `variable.cpp` | Sets `retains_grad_`; forces a non-leaf's grad to be kept |
| `torch.set_grad_enabled(bool)` | `grad_mode.py` | Turns recording on or off for the thread |
| `torch.inference_mode()` | `grad_mode.py` | Removes autograd keys, disables version counters |
| `Tensor.grad` setter | `autograd_meta.cpp` | Replaces `grad_`; checks dtype/shape |
| `TORCH_USE_CUDA_DSA` | build env | Adds device-side assertions (not autograd specific) |

## How it connects

- Section 02 uses `gradient_edge` to build `next_edges` for every new node.
- Section 03 writes `grad_fn` and `output_nr` through `set_gradient_edge` after each op.
- Section 04 saves the version counter from this metadata.
- Section 05 reads `grad_fn` and `grad_accumulator` to seed the engine.
- Section 06 implements the `AccumulateGrad` node that updates `grad_`.
- Section 09 changes the dispatch keys and the version-counter behavior.
- Section 10 stores tangents in `fw_grad_`.

## Not confirmed

- The exact size of `AutogradMeta` in bytes is not asserted anywhere in the code I read.
- The claim that `autograd_meta_` is always null for inference tensors is implied by the inference-mode design notes but I did not trace every construction path.
- I did not read the full `python_variable.cpp` attribute table. The hook fields shown are the ones declared in the header.
