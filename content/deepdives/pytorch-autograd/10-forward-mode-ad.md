# 10. Forward-mode AD

> Scope: `torch/csrc/autograd/forward_grad.h`, `forward_grad.cpp`, `torch/csrc/autograd/autograd_meta.cpp` (`set_fw_grad`, `fw_grad`), `torch/autograd/forward_ad.py`, `tools/autograd/load_derivatives.py`, `tools/autograd/gen_variable_type.py` (forward derivative emission). Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    L["dual_level context"] --> REG["ForwardADLevel registry (process-wide)"]
    REG --> L0["level 0"]
    REG --> L1["level 1 (nested)"]
    X["x"] --> MD["make_dual(x, tangent)"]
    MD --> D["dual tensor x"]
    D --> AM["AutogradMeta::fw_grad_"]
    AM --> FG["ForwardGrad: map level -> tangent"]
    FG --> L0
    D --> OP["y = x.sin()"]
    OP --> JD["derivatives.yaml result: JVP formula"]
    JD --> YD["y with tangent cos(x) * x_t"]
    YD --> UD["unpack_dual(y)"]
    UD --> PR["primal y"]
    UD --> TG["tangent y_t"]
    L0 -->|"exit level"| CL["ForwardGrad::reset for every registered grad"]
```

Forward mode carries a tangent alongside every value. The tangent is stored on the tensor's `AutogradMeta`, in a per-level map. Levels are a process-wide registry so that tangents can be cleared when a level exits.

## What this part does

Reverse mode (sections 03 to 08) needs one backward pass per output gradient. Forward mode computes a Jacobian-vector product in one forward pass: give it a tangent vector `v`, get `J v`.

PyTorch supports both. Forward mode is useful for functions with many outputs and few inputs, for Hessian-vector products, and for `torch.func.jvp`.

This part explains:

- how a tangent is attached to a tensor (`make_dual`);
- how tangent values are stored per nesting level (`ForwardGrad`);
- how a level is entered and exited (`ForwardADLevel`);
- how each operator computes its output tangent (the `result:` formulas in `derivatives.yaml`);
- how views and in-place ops keep tangents consistent.

## File map

| Path | One line |
| - | - |
| `torch/csrc/autograd/forward_grad.h` | `ForwardADLevel`, `ForwardGrad`, the `[ Using ForwardGrad ]` note |
| `torch/csrc/autograd/forward_grad.cpp` | The process-wide level vector and its locking |
| `torch/csrc/autograd/autograd_meta.cpp` | `set_fw_grad`, `fw_grad`, layout checks, view propagation |
| `torch/csrc/autograd/variable.h` | `AutogradMeta::fw_grad_` field |
| `torch/autograd/forward_ad.py` | `dual_level`, `make_dual`, `unpack_dual`, `enter_dual_level`, `exit_dual_level` |
| `tools/autograd/derivatives.yaml` | `result:` JVP formulas |
| `tools/autograd/load_derivatives.py` | Expands `auto_element_wise` and `auto_linear` shorthands |
| `tools/autograd/gen_variable_type.py` | Emits tangent computation and `_set_fw_grad` calls |

## How it works, step by step

### Levels

A level is an integer that identifies one forward-AD invocation. It is needed because forward AD can nest: computing the JVP of a JVP gives a second-order term, and each layer must keep its tangents separate.

`ForwardADLevel` is the registry entry:

```cpp
struct ForwardADLevel {
  static uint64_t get_next_idx();
  static void release_idx(uint64_t idx);
  static std::shared_ptr<ForwardADLevel> get_by_idx(uint64_t idx);
  static std::shared_ptr<ForwardADLevel> try_get_by_idx(uint64_t idx);
  static bool has_any_level();
  void erase(const std::shared_ptr<ForwardGrad>& grad);
  void insert(std::shared_ptr<ForwardGrad> grad);
 private:
  std::unordered_set<std::shared_ptr<ForwardGrad>> grads_;
  std::mutex mutex_;
  uint64_t idx_;
};
```

The registry is a global vector, not thread-local. The comment explains why: an `int` handle stays simple, and forward AD works across threads. The cost is that entering and exiting levels must be synchronized by the user if done from several threads.

`get_next_idx` creates a level, `release_idx` destroys it. When a level is destroyed, it resets every `ForwardGrad` registered with it, so tangents do not survive their level.

### ForwardGrad

`ForwardGrad` is the per-tensor container:

```cpp
struct ForwardGrad : std::enable_shared_from_this<ForwardGrad> {
  void set_value(at::Tensor value, uint64_t level);
  void reset(uint64_t level, bool update_level = true);
  const at::Tensor& value(uint64_t level) const;
  bool contains(uint64_t level);
  bool empty() const;
  void clear();
 private:
  std::unordered_map<uint64_t, at::Tensor> content_;
  mutable std::mutex mutex_;
};
```

It maps level to tangent. `set_value` registers itself with the level and inserts the tangent. `reset` removes the tangent and unregisters. `clear` is called by the owning object's destructor.

The `[ Using ForwardGrad ]` note states the ownership rule: the `shared_ptr` must be uniquely owned by exactly one object (`AutogradMeta` or `SavedVariable`), and that object must call `clear()` on destruction. The level holds a copy of the pointer only to be able to reset it, so a cycle is avoided by the explicit clear.

`content_` is guarded by a mutex because level destruction can run on another thread while a tensor is being read.

### make_dual and unpack_dual

`make_dual(tensor, tangent, level=None)`:

- requires an active level (`level >= 0`);
- requires both tensors to be floating point or complex;
- returns a new tensor that aliases `tensor` and has `tangent` stored in its `ForwardGrad` at that level.

`unpack_dual(tensor, level=None)` returns a named tuple `(primal, tangent)`. The primal is a view with the tangent removed (`_fw_primal`), and the tangent is the stored value or `None`.

The Python functions are thin wrappers over `torch._functorch.predispatch` operations, so they also work under functorch transforms.

`dual_level` is the context manager that calls `enter_dual_level` and `exit_dual_level`. Its docstring notes that nesting is not the intended user API; `torch.func.jvp` handles higher-order cases.

### Where the tangent lives

`AutogradMeta` has a field `std::shared_ptr<ForwardGrad> fw_grad_`. It is created lazily by `set_fw_grad`.

The accessor `fw_grad(level, self)` has a subtle job. If this tensor has no tangent at the level but is a view whose base does, it returns the corresponding view of the base's tangent. That is case 5 in the note: changes on the base must be visible through all views.

### Setting a tangent: layout and views

`AutogradMeta::set_fw_grad(new_grad, self, level, is_inplace_op)` enforces a layout contract: the tangent must have the same metadata as the primal. Metadata here means same storage properties, same size, strides, storage offset, conjugate and negative bits.

Why so strict? Because composite operators may branch on properties of the primal, and the tangent must follow the same branch. When the layouts differ, the code creates `_new_zeros_with_same_feature_meta(new_grad, self)` and copies.

For in-place ops on views, there is extra work. If the view has no tangent yet but its base does not either, `set_fw_grad` creates a zero tangent on the base, takes a view of it, copies the incoming tangent into that view, and uses it. This keeps the invariant that a view's tangent is a view of its base's tangent.

Setting a tangent twice is only allowed for in-place ops, and only as a no-op with the same tensor. The code asserts this.

The view/base invariant as a picture:

```mermaid
flowchart TD
    subgraph OK["after set_fw_grad on a view"]
        B1["base: ForwardGrad{level 0: t_base}"]
        V1["view: ForwardGrad{level 0: view(t_base)}"]
        B1 -->|"same storage, view maps"| V1
    end
    subgraph NEW["view has no tangent, base has none either"]
        B2["base: no ForwardGrad"]
        V2["view: set_fw_grad(t)"]
        V2 --> C1["create zero tangent on base"]
        C1 --> C2["take a view of it"]
        C2 --> C3["copy t into the view"]
        C3 --> B3["base owns zeros, view owns a view of them"]
    end
```

### Views: forward_info

Section 01 described `DifferentiableViewMeta` with `backward_info_` and `forward_info_`. For forward AD, the view records `view_fn_` and `rev_view_fn_` so tangents can be pushed forward and pulled back through the view. `as_view` in the ADInplaceOrView kernel fills both.

### Computing tangents: result formulas

Every differentiable op can have a `result:` line in `derivatives.yaml`:

```yaml
- name: sin(Tensor self) -> Tensor
  self: grad * self.cos().conj()
  result: auto_element_wise
```

`auto_element_wise` is shorthand. `load_derivatives.py` expands it into a formula that combines the primal and tangent of each input, for elementwise ops. For `mul`, the explicit formula is `other_t * self_p + self_t * other_p`: product rule.

The naming convention is:

| Suffix | Meaning |
| - | - |
| `_p` | primal value |
| `_t` | tangent value |
| `_new_fw_grad_opt` | computed output tangent, optional |

The generated wrapper does three things around the call:

1. `emit_any_has_forward_grad` checks `isFwGradDefined` on the inputs. No tangent, no work.
2. After the call, `emit_fw_derivatives` computes the formula and calls `_set_fw_grad` on each output.
3. If the op has no `result` formula and a tangent is present, `emit_forbid_fw_derivatives` raises: "Trying to use forward AD with <op> that does not support it". This is an explicit error, not silent zeros.

The helper functions `toNonOptFwGrad` and `toNonOptPrimal` handle optional tensors, converting a missing value into an undefined tensor or a zero where the formula needs one.

### Saved tensors and forward mode

`SavedVariable::save_metadata` stores the tangent at level 0 in `fw_grad_`, and `unpack` reattaches it. This matters for `create_graph` and for custom Functions that save dual tensors.

### Interaction with inference mode and reverse mode

`inference_mode` sets `fw_grad_mode_` to false (section 09). `no_grad` does not: forward AD is independent of reverse-mode grad mode.

A dual tensor can also be a reverse-mode graph participant. `make_dual` is backward differentiable, so `torch.func.jvp` inside `torch.func.grad` works.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `ForwardADLevel` | `forward_grad.h` | `grads_`, `mutex_`, `idx_` | Registry entry for one level |
| `ForwardGrad` | `forward_grad.h` | `content_` (level to tensor), `mutex_` | Tangents of one tensor |
| `AutogradMeta` | `variable.h` | `fw_grad_` | Per-tensor storage |
| `DifferentiableViewMeta` | `variable.h` | `forward_info_` | View mapping for tangents |
| `UnpackedDualTensor` | `forward_ad.py` | `primal`, `tangent` | Python return type |

## Pseudocode

```python
# simplified from forward_grad.h, autograd_meta.cpp and gen_variable_type.py

class ForwardADLevel:
    registry = {}          # idx -> level, process-wide
    def __init__(self, idx):
        self.idx = idx
        self.grads = set()
    def __del__(self):
        for g in list(self.grads):
            g.reset(self.idx, update_level=False)

class ForwardGrad:
    def __init__(self):
        self.content = {}   # level -> tangent
    def set_value(self, value, level):
        ForwardADLevel.registry[level].grads.add(self)
        self.content[level] = value
    def reset(self, level, update_level=True):
        if update_level:
            ForwardADLevel.registry[level].grads.discard(self)
        del self.content[level]
    def value(self, level):
        return self.content.get(level, undefined)

def make_dual(tensor, tangent, level):
    assert level >= 0
    dual = alias(tensor)          # shares storage
    dual.autograd_meta().set_fw_grad(tangent, tensor, level, is_inplace_op=False)
    return dual

def sin_wrapper(self):
    any_fw = self._fw_grad(0).defined()
    out = redispatch_below_autograd(sin, self)
    if any_fw:
        self_t = toNonOptFwGrad(self)
        self_p = toNonOptPrimal(self)
        out_new_fw_grad = self_t.cos() * self_p  # simplified element-wise expansion
        out._set_fw_grad(out_new_fw_grad, 0, is_inplace_op=False)
    return out
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `torch.autograd.forward_ad.dual_level()` | `forward_ad.py` | Enters and exits a level |
| `make_dual(x, v)` / `unpack_dual(x)` | `forward_ad.py` | Attach and read a tangent |
| `torch.func.jvp(f, primals, tangents)` | `_functorch` | Higher-level JVP that manages levels |
| `result:` in `derivatives.yaml` | codegen | Per-op JVP formula |
| `torch.autograd.forward_ad._set_fwd_grad_enabled(bool)` | `_C` | Global forward-mode switch |
| `inference_mode()` | `grad_mode.py` | Disables forward AD |

## How it connects

- Section 01 defines `AutogradMeta` and `DifferentiableViewMeta`, where tangents live.
- Section 03 generates the forward wrappers that compute the `result:` formula.
- Section 04 saves and restores tangents in `SavedVariable`.
- Section 09 owns the `fw_grad_mode_` flag and inference-mode interaction.
- Section 11 uses `jvp` as one of the functorch transforms.
- Section 12 and 14 see tangents as ordinary tensor values when capturing graphs.

## Not confirmed

- I did not run a forward-AD example; the behavior is read from the code and docstrings.
- The exact expansion of `auto_element_wise` is in `load_derivatives.py`, which I read only at the branch that rejects in-place variants.
- The concurrency rules are summarized from the long comment in `forward_grad.h`, not from a stress test.
- The `predispatch` layer used by `make_dual` was not read in detail.
