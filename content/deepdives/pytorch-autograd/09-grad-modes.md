# 09. Grad modes

> Scope: `c10/core/AutogradState.h`, `AutogradState.cpp`, `GradMode.h`, `InferenceMode.h`, `torch/csrc/autograd/grad_mode.h`, `torch/csrc/autograd/InferenceMode.h`, `torch/autograd/grad_mode.py`, `torch/_C/__init__.pyi` (`is_grad_enabled`). Source: PyTorch commit 3c506be.

## In one picture

```mermaid
stateDiagram-v2
    [*] --> Grad
    Grad --> NoGrad: "no_grad / set_grad_enabled(False)"
    NoGrad --> Grad: "enable_grad / set_grad_enabled(True)"
    NoGrad --> Inference: "inference_mode()"
    Inference --> NoGrad: "exit restores previous state"
    Grad --> Inference: "inference_mode()"
    Inference --> Grad: "exit restores previous state"
    Grad --> FwOff: "forward_ad exits dual level"
    FwOff --> Grad: "forward_ad enters dual level"
```

The modes form a stack, not a single switch. Each context manager saves the previous state and restores it on exit, so nesting works. Inference mode is the strongest: it changes both the flags and the dispatch keys.

## What this part does

Sections 03 to 08 described what happens when autograd is on. This part describes how PyTorch decides whether it is on.

There are four related flags:

- **grad mode**: record reverse-mode graph nodes?
- **inference mode**: a stronger, faster off-switch that also disables version counters and view tracking?
- **forward grad mode**: compute forward-mode tangents?
- **multithreading enabled**: may the engine use one thread per device?

They are stored together in one thread-local `AutogradState`. Two smaller flags ride along: `view_replay_enabled` and `grad_layout_enforcement_enabled`.

The input is a call to a context manager or a decorator. The output is the flag state during a block of code, and for inference mode also a changed dispatch key set.

## File map

| Path | One line |
| - | - |
| `c10/core/AutogradState.h` | The six bit-field flags and their accessors |
| `c10/core/AutogradState.cpp` | The single `thread_local` instance |
| `c10/core/GradMode.h` | `GradMode`, `AutoGradMode`, `NoGradGuard`, `AutoFwGradMode` |
| `c10/core/InferenceMode.h` | `InferenceMode` guard, with the long note on TLS state |
| `torch/csrc/autograd/grad_mode.h` | `using GradMode = at::GradMode` for backward compatibility |
| `torch/csrc/autograd/InferenceMode.h` | `using InferenceMode = c10::InferenceMode` |
| `torch/autograd/grad_mode.py` | Python context managers and decorators |

## How it works, step by step

### One thread-local state

`AutogradState` is a plain struct of bit-fields:

```cpp
bool grad_mode_ : 1 = true;
bool inference_mode_ : 1 = false;
bool fw_grad_mode_ : 1 = true;
bool multithreading_enabled_ : 1 = true;
bool view_replay_enabled_ : 1 = false;
bool grad_layout_enforcement_enabled_ : 1 = true;
```

There are static `get_tls_state()` and `set_tls_state(state)` methods. The storage is:

```cpp
constinit thread_local AutogradState autograd_state_tls = AutogradState(...);
```

`thread_local` is the key word. Two Python threads can have different grad modes. A new thread starts with the defaults, not with the parent's state. The engine copies the state into a `GraphTask` and restores it in each worker with `ThreadLocalStateGuard` (section 05), which is how `create_graph` reaches the worker threads.

### GradMode and its guards

`c10::GradMode` is a thin static interface:

```cpp
static bool is_enabled();          // get_tls_state().get_grad_mode()
static void set_enabled(bool);     // get_tls_state().set_grad_mode(...)
```

`AutoGradMode` is the RAII guard. It stores `prev_mode`, sets the new value, and restores on destruction. `NoGradGuard` is `AutoGradMode(false)`.

`AutoFwGradMode` does the same for `fw_grad_mode_`. It is separate because reverse and forward mode can be toggled independently.

The full list of guards:

| Guard | Flags changed |
| - | - |
| `AutoGradMode(bool)` | `grad_mode_` |
| `NoGradGuard` | `grad_mode_ = false` |
| `AutoFwGradMode(bool)` | `fw_grad_mode_` |
| `InferenceMode(bool)` | all four main flags plus the dispatch keyset |
| `AutoDispatchBelowAutograd` | dispatch keys only |
| `AutoDispatchBelowADInplaceOrView` | dispatch keys only |

How the modes combine:

```mermaid
flowchart TD
    DEF["default<br/>grad on, inference off, fw on"] --> NG["no_grad<br/>grad off only"]
    NG --> EG["enable_grad<br/>grad on again"]
    DEF --> IM["inference_mode<br/>grad off, fw off, multithreading off<br/>autograd keys excluded, ADInplaceOrView removed"]
    IM --> EG2["enable_grad inside inference_mode<br/>grad flag true, but keys still excluded<br/>nothing is recorded"]
    IM --> EXIT["exit<br/>restore exact prior keyset and flags"]
    DEF --> FW["dual_level / AutoFwGradMode<br/>independent of grad mode"]
    NG --> FW
```

### Inference mode

`InferenceMode` is the most interesting guard. Its constructor saves both the previous `AutogradState` and the previous local dispatch key set, then applies:

```cpp
AutogradState::set_tls_state(AutogradState(
    /* grad_mode */ !enabled,
    /* inference_mode */ enabled,
    /* fw_grad_mode */ !enabled,
    /* multithreading_enabled */ !enabled));

DispatchKeySet included = enabled
    ? prev_keyset.included_.remove(c10::DispatchKey::ADInplaceOrView)
    : prev_keyset.included_.add(c10::DispatchKey::ADInplaceOrView);
DispatchKeySet excluded = enabled
    ? (prev_keyset.excluded_ | c10::autograd_dispatch_keyset)
    : (prev_keyset.excluded_ - c10::autograd_dispatch_keyset);
```

So entering inference mode:

- turns grad mode off;
- turns forward grad mode off;
- turns multithreading off;
- removes `ADInplaceOrView` from the included keys;
- adds all autograd keys to the excluded set.

The result is that no autograd kernel can run. Not even the view/in-place bookkeeping kernel runs, which is why inference tensors do not get version counter bumps or view metadata.

The destructor restores both the flags and the exact previous keyset. The note in the header lists three design questions and their answers:

1. Why is `ADInplaceOrView` in the included set outside inference mode? So an in-place update to an inference tensor outside the mode can be detected and rejected.
2. Why not exclude it inside inference mode? Because a tensor that leaves inference mode may still be used in autograd later; the kernel is needed to prepare it.
3. Why does inference mode also set grad mode? Because it is a faster, more restrictive `no_grad`, and all the runtime checks that look at `GradMode::is_enabled()` must agree.

The last point has a consequence: `enable_grad` inside `inference_mode` sets `grad_mode_` back to true, but the autograd dispatch keys are still excluded, so nothing is recorded. The header says it plainly: setting inference mode sets grad mode, but not the reverse.

### What inference tensors lose

Inference tensors are created while inference mode is on. They have:

- no version counter. `tensor._version` raises "Inference tensors do not track version counter."
- no view tracking. A view is just a tensor with a different shape.
- no `grad_fn`, because no autograd kernel ran.

They cannot be saved for backward. `SavedVariable`'s constructor checks `is_inference` and raises (section 04). They also cannot be mutated outside inference mode: the `ADInplaceOrView` kernel raises for an in-place op on an inference tensor.

The intended use is data loading and evaluation, where no autograd interaction happens at all.

### Python API

`torch/autograd/grad_mode.py` defines the user-facing classes:

| Class | C++ behind it |
| - | - |
| `no_grad` | `torch.set_grad_enabled(False)` |
| `enable_grad` | `torch.set_grad_enabled(True)` |
| `set_grad_enabled(mode)` | `_C._set_grad_enabled(mode)` |
| `inference_mode(mode=True)` | `_C._set_inference_mode(mode)` |
| `set_multithreading_enabled(mode)` | `_C._set_multithreading_enabled(mode)` |
| `enforce_grad_layout_policy(mode)` | `_C._set_grad_layout_enforcement(mode)` |

All of them derive from `_DecoratorContextManager`, so they work as context managers and as decorators. `torch.is_grad_enabled()` reads the flag without changing it.

A subtle exception: factory functions with a `requires_grad` keyword, such as `torch.nn.Parameter(...)`, still produce tensors that require grad inside `no_grad`. They call `set_requires_grad` directly, and that does not consult grad mode. `compute_requires_grad` is what grad mode gates, and it runs in op wrappers, not in factories.

### Forward grad mode

`fw_grad_mode_` controls whether forward-mode AD runs. `torch.autograd.forward_ad.enter_dual_level()` and `exit_dual_level()` manage the dual levels, and `make_dual` / `unpack_dual` create and read dual tensors. `inference_mode` turns this flag off too, which is why the docs say inference mode disables forward AD.

Section 10 covers the forward-mode machinery; this section only notes the flag.

### The two smaller flags

- `view_replay_enabled_`: when true, views are replayed during backward instead of using saved tensors. It is set by `torch.autograd.graph._set_view_replay_enabled`.
- `grad_layout_enforcement_enabled_`: when true, `AccumulateGrad` warns if `.grad` does not obey the gradient layout contract (section 06).

Both are thread-local for the same reason as grad mode.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `AutogradState` | `AutogradState.h` | six bit-fields | The whole mode state |
| `AutoGradMode` | `GradMode.h` | `prev_mode` | Reverse-mode RAII |
| `NoGradGuard` | `GradMode.h` | inherits `AutoGradMode` | Shorthand for off |
| `AutoFwGradMode` | `GradMode.h` | `prev_mode` | Forward-mode RAII |
| `InferenceMode` | `InferenceMode.h` | `prev_mode`, `prev_keyset` | Strongest guard |
| `no_grad` / `enable_grad` / `inference_mode` | `grad_mode.py` | Python context managers | User API |

## Pseudocode

```python
# simplified from c10/core/AutogradState.h, GradMode.h and InferenceMode.h

class AutogradState:
    grad_mode = True
    inference_mode = False
    fw_grad_mode = True
    multithreading_enabled = True
    view_replay_enabled = False
    grad_layout_enforcement_enabled = True

tls = threading.local()   # one AutogradState per thread

class AutoGradMode:
    def __init__(self, enabled):
        self.prev = tls.state.grad_mode
        tls.state.grad_mode = enabled
    def __exit__(self):
        tls.state.grad_mode = self.prev

class NoGradGuard(AutoGradMode):
    def __init__(self):
        super().__init__(False)

class InferenceMode:
    def __init__(self, enabled=True):
        self.prev_state = copy(tls.state)
        self.prev_keyset = tls.dispatch_keyset
        tls.state = AutogradState(
            grad_mode=not enabled,
            inference_mode=enabled,
            fw_grad_mode=not enabled,
            multithreading_enabled=not enabled)
        if enabled:
            tls.dispatch_keyset.included.remove(ADInplaceOrView)
            tls.dispatch_keyset.excluded.add_all(AUTOGRAD_KEYS)
        else:
            tls.dispatch_keyset.included.add(ADInplaceOrView)
            tls.dispatch_keyset.excluded.remove_all(AUTOGRAD_KEYS)
    def __exit__(self):
        tls.state = self.prev_state
        tls.dispatch_keyset = self.prev_keyset
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `torch.no_grad()` | `grad_mode.py` | Reverse-mode off |
| `torch.enable_grad()` | `grad_mode.py` | Reverse-mode on |
| `torch.set_grad_enabled(mode)` | `grad_mode.py` | Set explicitly |
| `torch.inference_mode(mode=True)` | `grad_mode.py` | Strongest off-switch |
| `torch.autograd.set_multithreading_enabled(mode)` | `grad_mode.py` | Engine threads |
| `torch.autograd.graph._set_view_replay_enabled(mode)` | `graph.py` | View replay in backward |
| `torch.autograd.forward_ad.enter_dual_level()` | `forward_ad` | Forward-mode level |

## How it connects

- Section 01 notes that inference tensors lack a version counter.
- Section 03 uses grad mode in `compute_requires_grad` and creation meta.
- Section 04 refuses to save inference tensors.
- Section 05 captures the state in `GraphTask` and restores it per worker.
- Section 06 reads grad mode to choose in-place versus out-of-place accumulation.
- Section 10 uses `fw_grad_mode_` for forward AD.
- Section 11 saves and restores all these modes around functorch transforms.

## Not confirmed

- I did not run nesting tests such as `enable_grad` inside `inference_mode`; the behavior is read from the note in `InferenceMode.h`.
- The exact Python binding names in `_C` may differ by release; I read the ones used in `grad_mode.py`.
- The view-replay flag is only noted here; its implementation is outside this section's scope.
