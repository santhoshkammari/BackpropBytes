# 11. torch.func transforms

> Scope: `torch/_functorch/apis.py`, `eager_transforms.py`, `vmap.py`, `make_functional.py`, `functional_call.py`, `pytree_hacks.py`, `autograd_function.py`. Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    U["torch.func.vmap / grad / vjp / jvp / jacrev / jacfwd"] --> API["apis.py: validate args, build wrapper"]
    API --> ET["eager_transforms.py"]
    API --> VM["vmap.py"]
    ET --> GRAD["_vjp_with_argnums: grad nesting + enable_grad"]
    ET --> JVP["jvp: jvp nesting + make_dual"]
    GRAD --> AG["_autograd_grad -> torch.autograd.grad"]
    JVP --> DL["dual_level + ForwardGrad"]
    VM --> BT["BatchedTensor at level L (VmapPhysicalView)"]
    AG --> ENG["Engine"]
    DL --> GEN["generated Autograd kernels"]
    BT --> GEN
    GEN --> DISP["Dispatcher with transform keys active"]
    DISP --> STACK["Dynamic layer stack: vmap, grad, jvp, functionalize"]
    STACK --> BASE["Backend kernels"]
    GRAD --> JAC["jacrev = vmap over vjp"]
    JVP --> JACF["jacfwd = vmap over jvp"]
```

A transform is not a rewrite of the function. It is a wrapper that changes the interpreter state around the call: a vmap level, a grad level, a dual level, or a combination. The function runs unchanged, and the dispatcher routes each op according to the active transforms.

## What this part does

`torch.func` is the composable function-transform API: `vmap`, `grad`, `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `functional_call`. It lives in `torch/_functorch`, and `torch.func` re-exports it.

The design goal is composability. `vmap(grad(f))`, `jacrev(jacfwd(f))` and `vmap(vjp(f))` all work without special cases for each combination. This is achieved by making each transform a layer in a stack, and by making tensors carry the extra state each layer needs:

- vmap wraps a tensor in a `BatchedTensor` with a batch dimension and a level.
- reverse-mode grad tracks a nesting level and runs the inner function with grad enabled.
- forward-mode jvp enters a dual level and makes dual tensors.
- functionalization (used by the AOT path) removes mutation.

Inputs are ordinary Python functions and pytrees of tensors. Outputs are transformed functions with the same call shape, plus the transform-specific extras (a vjp closure, a tangent, a Jacobian).

## File map

| Path | One line |
| - | - |
| `torch/_functorch/apis.py` | Public API: `vmap`, `grad`, `grad_and_value`, `chunk_vmap` |
| `torch/_functorch/eager_transforms.py` | `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `_autograd_grad`, nesting helpers |
| `torch/_functorch/vmap.py` | `vmap_impl`, batched input/output processing, chunked vmap, `restore_vmap` |
| `torch/_functorch/make_functional.py` | Splits a module into a functional form plus parameter pytree |
| `torch/_functorch/functional_call.py` | Calls a module with replacement parameters and buffers |
| `torch/_functorch/autograd_function.py` | Support for `autograd.Function` under transforms |
| `torch/_functorch/pytree_hacks.py` | Helpers for pytree validation |
| `torch/csrc/autograd/python_function.cpp` | `_unwrap_dead_wrappers`, `are_functorch_transforms_active` |

## How it works, step by step

### Pytrees

Every transform flattens its arguments with `tree_flatten` and unflattens results with `tree_unflatten`. A pytree is any nested structure of tuples, lists, dicts and tensors. The tree spec is compared before and after: `jvp` checks that primals and tangents have the same structure, and `vjp` checks that cotangents match the output structure.

This is why the APIs can accept `{"x": tensor, "y": [tensor, 3]}` without per-type code.

### vmap

`vmap_impl` does:

1. `_process_batched_inputs(in_dims, args, func)`: validates `in_dims`, finds the batch size from the first batched input, and checks that all batched inputs agree. It flattens args and records the tree spec.
2. `_flat_vmap`: enters a vmap nesting level, wraps each batched input into a `BatchedTensor` with `_create_batched_inputs`, calls the function, and unwraps with `_unwrap_batched`.

A `BatchedTensor` is a tensor with a hidden batch dimension. The underlying `BatchedTensorImpl` stores the physical tensor, a `BatchDim` (level and dimension), and logical sizes that hide the batch dim. From the function's point of view, `x` has shape `(D,)`; physically it has shape `(B, D)`.

Every operator that receives a batched tensor must have a batching rule. Rules are registered in `torch/_functorch/` and in ATen (`batched` kernels). If no rule exists, vmap raises instead of computing something wrong.

Nesting is tracked by a global level counter: `_vmap_increment_nesting(batch_size, randomness)` returns a level and `_vmap_decrement_nesting` releases it. `randomness` controls what happens to random ops: `"error"` raises, `"same"` gives the same random values to every batch element, `"different"` gives independent values.

`chunk_vmap` runs vmap in chunks over the batch dimension, which trades speed for memory. `restore_vmap` is the pausable variant used by `autograd.Function` with `generate_vmap_rule=True`.

### vjp and grad

`vjp(func, *primals)` returns `(output, vjp_fn)`.

`_vjp_with_argnums`:

1. Enters a grad nesting level with `grad_increment_nesting`.
2. Enables grad unconditionally, because a transform must not inherit an outer `no_grad` (see `NOTE [grad and vjp interaction with no_grad]`).
3. Marks the requested primals as differentiable with `_create_differentiable`, which sets a wrapper flag read by the grad interpreter.
4. Calls the function.
5. Returns the output and a closure.

The closure flattens the cotangents, checks their structure against the output, and calls `_autograd_grad`. That helper calls `torch.autograd.grad` with `create_graph=True` by default, `allow_unused=True`, and with compiled autograd disabled. Missing gradients become zeros.

`grad` is `vjp` plus an index into the result tuple. `grad_and_value` also returns the primal output. `value_and_grad` is the same in the other order.

The "differentiable" wrappers are not ordinary tensors. They carry a level so the grad interpreter knows which layer they belong to. `_wrap_all_tensors` wraps non-differentiated arguments at the same level, so they are treated as constants. `_unwrap_dead_wrappers` removes wrappers whose level has exited, which can happen when a closure is called after the transform returned.

### jvp

`jvp(func, primals, tangents)` returns `(output, tangent_out)`.

The implementation:

1. Validates that primals and tangents have the same pytree structure.
2. Enters a jvp nesting level.
3. Enables forward grad mode with `_set_fwd_grad_enabled(True)`.
4. If this is the outermost jvp, enters a `dual_level`; nested jvps reuse the level and rely on the level counter.
5. Calls `make_dual(p, t)` for each primal/tangent pair.
6. Calls the function on the duals.
7. Unpacks each output dual into `(primal, tangent)` with `safe_unpack_dual`, which also checks the `strict` flag.

Because `make_dual` is itself backward differentiable, `jvp` composes with `grad`.

### jacrev, jacfwd, hessian

- `jacrev(f)` is `vmap(vjp(f))` over the output basis: one row of the Jacobian per output element.
- `jacfwd(f)` is `vmap(jvp(f))` over the input basis: one column per input element.
- `hessian(f)` is `jacfwd(jacrev(f))` by default.

The composition, drawn as data flow:

```mermaid
flowchart LR
    subgraph JR["jacrev"]
        X1["x (D,)" ] --> V1["vjp(f)"]
        V1 --> O1["output"]
        V1 --> CL1["vjp_fn"]
        B1["standard basis of output<br/>(one vector per element)"] --> VM1["vmap over vjp_fn"]
        CL1 --> VM1
        VM1 --> J1["Jacobian rows"]
    end
    subgraph JF["jacfwd"]
        B2["standard basis of input"] --> VM2["vmap over jvp(f)"]
        X2["x"] --> VM2
        VM2 --> J2["Jacobian columns"]
    end
    J1 --> H["hessian = jacfwd(jacrev(f))"]
    J2 --> H
    CH["chunk_size"] -.-> VM1
    CH -.-> VM2
```

`vmap` does the batching, so the basis vectors never become a Python loop. `chunk_size` limits how many basis vectors are materialized at once.

The basis construction is the interesting part. `_construct_standard_basis_for` makes identity-like tensors without materializing a full identity matrix, and `_chunked_standard_basis_for_` does it in chunks to limit memory. `jacrev` also has a `chunk_size` argument that controls how many basis vectors are processed at once.

`jacrev` can preallocate the result or stack rows, depending on whether the output shape is known. The code has two paths, `compute_jacobian_stacked` and `compute_jacobian_preallocate_and_copy`.

### functional_call and make_functional

`make_functional(module)` returns a functional version of the module plus a pytree of parameters and buffers. `functional_call(module, params_and_buffers, args)` calls the module with temporary replacements, restoring the originals afterwards. It is implemented with a `_swap_tensors` style context that replaces the module's parameters by the given tensors.

This is how the transforms apply to models: extract the state, pass it as explicit arguments, and let `vmap` or `grad` treat it as a pytree.

### autograd.Function under transforms

Section 07 showed that `THPFunction_apply` checks `are_functorch_transforms_active()`. If a transform is active and the Function is new-style (`setup_context` defined), it routes to `call_custom_function_call` in `torch/_functorch/autograd_function.py`. That module implements `vmap`, `jvp` and `grad` rules for custom Functions, or falls back to running the Function with the transform temporarily paused.

The old-style `forward(ctx, ...)` signature is rejected under transforms because there is no clean way to separate the forward inputs from the ctx mutation.

### Transform stack and dispatch

Each transform has a corresponding interpreter key. When an op runs, the dispatcher sees the highest-priority transform key, and the functorch interpreter pops that layer, applies the transform's rule, and redispatches. The layers are unwound in order.

From the Python side, the visible evidence is:

- `are_functorch_transforms_active()` in `python_function.cpp`;
- `_unwrap_dead_wrappers`;
- the `FuncTorch*` dispatch keys and `DispatchKey::Python` in `DispatchKey.h`;
- `torch._C._functorch` exposing nesting counters.

The C++ interpreter itself lives in `torch/csrc/functorch`, which is outside the sparse checkout for this guide, so this section describes the Python-visible contract.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `BatchedTensorImpl` | `aten/src/ATen/LegacyBatchedTensorImpl.h` | physical tensor, `BatchDim`, logical sizes | Hidden batch dimension |
| `BatchDim` | same | `level`, `dim` | Which vmap layer and where |
| `TreeSpec` | `torch/utils/_pytree.py` | tree structure | Flatten/unflatten contract |
| `JVP_NESTING` | `eager_transforms.py` | global int | Depth of jvp transforms |
| `grad` level | `torch._C._functorch` | int | Depth of reverse-mode transforms |
| `UnpackedDualTensor` | `forward_ad.py` | `primal`, `tangent` | jvp output pair |

## Pseudocode

```python
# simplified from torch/_functorch/eager_transforms.py and vmap.py

def vjp(func, *primals):
    level = grad_increment_nesting()          # interpreter layer
    with enable_grad():
        primals = wrap_all_tensors(primals, level)
        diff = create_differentiable(primals, level)   # mark as inputs
        output = func(*diff)
        flat_out, out_spec = tree_flatten(output)

        def vjp_fn(cotangents):
            flat_cot, cot_spec = tree_flatten(cotangents)
            assert cot_spec == out_spec
            grads = _autograd_grad(flat_out, flat(diff), flat_cot,
                                  retain_graph=True, create_graph=True)
            return tree_unflatten(grads, primals_spec)
        return output, vjp_fn
    # level exits here; wrappers become "dead" and are unwrapped later

def jvp(func, primals, tangents):
    assert tree_structure(primals) == tree_structure(tangents)
    level = jvp_increment_nesting()
    with set_fwd_grad_enabled(True):
        with (dual_level() if level == 1 else nullcontext()):
            duals = [make_dual(p, t) for p, t in zip(flat(primals), flat(tangents))]
            result = func(*unflatten(duals, primals_spec))
            flat_res, spec = tree_flatten(result)
            out = [unpack_dual(d) for d in flat_res]
            return (unflatten([o.primal for o in out], spec),
                    unflatten([o.tangent for o in out], spec))

def vmap(func, in_dims=0, out_dims=0, randomness="error", chunk_size=None):
    # simplified: one transform layer
    batch_size, flat_in_dims, flat_args, args_spec = process_batched_inputs(in_dims, args)
    level = vmap_increment_nesting(batch_size, randomness)
    try:
        batched = [BatchedTensor(a, level, d) if d is not None else a
                   for a, d in zip(flat_args, flat_in_dims)]
        outputs = func(*unflatten(batched, args_spec))
        return unwrap_batched(outputs, out_dims, level, batch_size)
    finally:
        vmap_decrement_nesting()
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `in_dims` / `out_dims` | `vmap`, `chunk_vmap` | Batch dimension of each input and output |
| `randomness` | `vmap` | `"error"`, `"same"` or `"different"` for random ops |
| `chunk_size` | `vmap`, `jacrev` | Memory/speed trade-off |
| `argnums` | `grad`, `jacrev`, `jacfwd` | Which arguments to differentiate |
| `has_aux` | all | Split the output into `(output, aux)` |
| `strict` | `jvp` | Error if the tangent is None |
| `create_graph` | `vjp` closure | Whether the VJP graph is differentiable |
| `generate_vmap_rule=True` | `autograd.Function` | Enables `restore_vmap` support |

## How it connects

- Section 07 maps `autograd.Function` into the C++ graph and checks for active transforms.
- Section 08 defines `torch.autograd.grad`, which `vjp` calls.
- Section 09 manages the grad and forward-grad mode flags that the transforms save and restore.
- Section 10 defines dual levels and `ForwardGrad`, which `jvp` uses.
- Section 12 uses functorch's `make_fx` and functionalization to capture graphs.
- Section 13 partitions those captured graphs.
- Section 14 compiles the result.

## Not confirmed

- The C++ functorch interpreter (`torch/csrc/functorch`) is outside the sparse checkout, so the dispatch-layer behavior is described from its Python-visible effects only.
- I did not run any transform composition; the nesting rules are read from the code and the notes.
- The exact batching-rule registration mechanism for ATen ops was not traced.
- `hessian`'s default composition and its `outer_jacobian` option were read only at the signature level.
- `torch/func/__init__.py` was not in the sparse checkout, so the public re-export is inferred from the module layout, not read.
