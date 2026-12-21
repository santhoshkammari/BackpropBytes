# 12. AOTAutograd

> Scope: `torch/_functorch/aot_autograd.py`, `torch/_functorch/_aot_autograd/` (`graph_compile.py`, `graph_capture.py`, `graph_capture_wrappers.py`, `collect_metadata_analysis.py`, `schemas.py`, `runtime_wrappers.py`, `functional_utils.py`, `input_output_analysis.py`, `autograd_cache.py`), `torch/_functorch/partitioners.py` (`default_partition`). Source: PyTorch commit 3c506be.

## In one picture

```mermaid
flowchart TD
    IN["f(*args) with grad-enabled tensors"] --> CAP["stage 1: capture"]
    CAP --> META["metadata pass under FunctionalTensorMode + FakeTensorMode"]
    META --> VMM["ViewAndMutationMeta: input_info, output_info, traced_tangents, saved tensors"]
    VMM --> JOINT["create_joint: run f and a backward with make_fx tracing"]
    JOINT --> JG["joint FX graph (forward ops + backward ops)"]
    JG --> PART["partition_fn (default_partition): split into fw and bw graphs"]
    PART --> FWG["forward graph"]
    PART --> BWG["backward graph"]
    FWG --> FWC["fw_compiler"]
    BWG --> BWC["bw_compiler"]
    FWC --> AF["AOTDispatchAutograd: rebuild as an autograd.Function"]
    BWC --> AF
    AF --> RW["RuntimeWrapper: replay mutations, aliases, RNG, subclass unwrap"]
    RW --> OUT["outputs with a working backward"]
```

AOTAutograd runs your function once under tracing, gets a plain FX graph of the forward, and also a graph of the backward. Both graphs are compiled. At runtime, the compiled forward runs inside a generated `autograd.Function`, so the backward is the compiled backward graph instead of eager autograd.

## What this part does

This is the bridge between eager autograd (sections 01 to 09) and compilation (section 14). The input is an ordinary callable over tensors; the output is a callable with the same contract that runs compiled code.

It solves four problems:

1. **Capture the backward, not just the forward.** Tracing only the forward gives a graph without gradients. AOTAutograd traces a *joint* graph: it runs the forward and then runs the backward of that forward while tracing, so both halves land in one FX graph.
2. **Make mutation and aliasing explicit.** Models mutate inputs, return views and reuse buffers. `ViewAndMutationMeta` records every mutation and alias so the runtime can replay them faithfully.
3. **Keep autograd semantics.** The compiled result is wrapped in a real `autograd.Function`, so `.backward()`, hooks, saved tensors and higher-order grad still behave.
4. **Cache the whole decision.** `autograd_cache.py` hashes the graph, metadata and config so a second run skips tracing and compilation.

It is used by `torch.compile` (via `aot_eager` and Inductor) and it is directly usable through `torch._functorch.aot_autograd.aot_function` and `aot_module`.

## File map

| Path | One line |
| - | - |
| `torch/_functorch/aot_autograd.py` | Public-ish entry points: `aot_function`, `aot_module`, `aot_module_simplified` |
| `_aot_autograd/schemas.py` | `AOTConfig`, `ViewAndMutationMeta`, `InputAliasInfo`, `OutputAliasInfo`, `SubclassMeta`, cache artifacts |
| `_aot_autograd/collect_metadata_analysis.py` | `run_functionalized_fw_and_collect_metadata`: runs the forward under functionalization and records metadata |
| `_aot_autograd/graph_capture_wrappers.py` | `fn_input_mutations_to_outputs`, `fn_prepped_for_autograd`, `create_joint`, `create_functionalized_fn`, `create_functional_call` |
| `_aot_autograd/graph_capture.py` | `aot_dispatch_base_graph` (inference), `aot_dispatch_autograd_graph` (joint trace) |
| `_aot_autograd/graph_compile.py` | `aot_stage1_graph_capture`, `aot_stage2_compile`, `_aot_stage2a_partition`, `_aot_stage2b_fw_compile` / `_bw_compile`, `aot_stage2_autograd`, `_aot_stage2c_make_autograd_function` |
| `_aot_autograd/runtime_wrappers.py` | `RuntimeWrapper`, `FunctionalizedRngRuntimeWrapper`, `AOTDispatchSubclassWrapper`, `AOTDedupeWrapper`, `AOTSyntheticBaseWrapper`, `AOTDispatchAutograd` |
| `_aot_autograd/functional_utils.py` | `to_fun`, `from_fun`, `has_data_mutation`, `has_metadata_mutation`, `MetadataKey`, `ViewMetaSequence` |
| `_aot_autograd/input_output_analysis.py` | Storage-overlap analysis and synthetic-base construction for aliased inputs |
| `_aot_autograd/autograd_cache.py` | `AOTAutogradCache`, `AOTAutogradCacheDetails`, `autograd_cache_key` |
| `torch/_functorch/partitioners.py` | `default_partition` and the min-cut partitioner (section 13) |

## How it works, step by step

### Entry points

`aot_function(fn, fw_compiler, bw_compiler=None, partition_fn=default_partition, decompositions=None, ...)` returns a wrapped callable. It flattens the pytree arguments, builds an `AOTConfig`, checks the autograd cache, and on a miss runs stage 1 and stage 2. `aot_module` lifts an `nn.Module`'s parameters and buffers into explicit inputs and calls `aot_module_simplified`.

`AOTConfig` is the serializable description of the job: the compilers, the partitioner, decompositions, `num_params_buffers`, `aot_id`, `keep_inference_input_mutations`, `static_input_indices`, `dynamic_shapes`, and `cache_info`. `to_cacheable()` projects it onto the fields that affect the cache key.

### Stage 1: metadata collection

`aot_stage1_graph_capture` first runs the forward once under `FunctionalTensorMode` and `FakeTensorMode` via `run_functionalized_fw_and_collect_metadata`. Functionalization rewrites every mutation into an out-of-place update plus an explicit copy-back, so the traced function is pure. Fake tensors give shapes and dtypes without allocating memory.

While the function runs, the mode records:

- **`input_info`** (`InputAliasInfo` per input): does it require grad, is it a leaf, was it mutated (data or metadata), does it alias another input, is it a view of an input, is its mutation hidden from autograd (inside `no_grad`)?
- **`output_info`** (`OutputAliasInfo` per output): is it a plain tensor, a view of an input, an alias of an intermediate, or a mutated input; plus its grad requirement and output type.
- **`traced_tangents`**: the fake tensors that will receive grad_outputs in the joint trace. These are the user outputs plus any mutated inputs, but not aliases or metadata-only mutations.
- **saved-tensor accounting**: how many tensors the backward will need, how many are graph inputs, how many have no version-counter check, and which saved inputs are mutated in the backward.
- **`grad_enabled_mutation` and `deterministic`**: the ambient state at trace time, saved so the runtime can restore it.
- **subclass metadata**: for tensor subclasses, how to recreate the subclass from its plain tensor.

`functional_utils.py` supplies the predicates: `has_data_mutation`, `has_metadata_mutation`, `are_all_mutations_hidden_from_autograd`, and the `MetadataKey` / `ViewMetaSequence` machinery that compares tensor metadata before and after.

The result is a `ViewAndMutationMeta` with roughly forty fields. The important ones: `input_info`, `output_info`, `num_intermediate_bases`, `traced_tangents`, `saved_tensor_is_graph_input`, `saved_tensor_inputs_mutated_in_bw`, `num_symints_saved_for_bw`, `static_input_indices`, `tokens`, `bw_donated_idxs`, `num_graphsafe_rng_states`, `mutated_inp_stream_indices`.

### Stage 2a: joint capture

`aot_dispatch_autograd_graph` builds the joint function:

- `fn_prepped_for_autograd` wraps the forward so that input mutations become extra outputs and so that the saved tensors are recorded in the order the backward will expect.
- `create_joint` returns a function that takes `(primals, tangents)`, runs the (functionalized) forward, then runs a backward pass seeded with the tangents. It uses `torch.autograd.grad` with `create_graph=True` semantics inside `make_fx` tracing, so every operation of both passes is recorded as FX nodes.
- The tangents are tagged so the partitioner can recognize them (`_is_tangent`).

`make_fx` traces through real dispatch, so the graph contains aten-level ops, not Python control flow. Decompositions from `decompositions` are applied during this trace to shrink the op set.

If the function needs no autograd (all inputs are inference-only, or no input requires grad), `aot_dispatch_base_graph` is used instead and there is no backward.

### Stage 2b: partition

`_aot_stage2a_partition` calls `partition_fn(joint_gm, joint_inputs, num_fwd_outputs=...)`. The contract is simple: return `(fw_module, bw_module)`.

`default_partition` keeps the original placement: a node is forward if it is tagged forward, is a primal input, or is a forward RNG seed/offset. Everything else, and everything that depends on a tangent, goes to the backward. The backward module's inputs are the tangents plus the saved tensors the forward produced. Section 13 covers the min-cut alternative, which chooses the split to minimize saved activations.

The partitioner also decides which saved tensors are recomputed in the backward instead of stored. `_categorize_saved_tensors_for_backward` in `graph_compile.py` sorts them, and `_compute_indices_of_inps_to_detach` finds inputs that must be detached before being saved.

### Stage 2b: compile both halves

`_aot_stage2b_fw_compile` and `_aot_stage2b_bw_compile` hand each graph to the compilers. In `torch.compile` these are Inductor; in tests they are often `aot_eager` or a backend that returns the graph unchanged.

Before compiling, the graphs go through `run_joint_graph_passes_on_hops` and the fw/bw graph passes. The output of the forward is not just the user outputs: it also carries mutated inputs, intermediate bases for aliased outputs, saved tensors for the backward, and RNG state.

### Stage 2c: rebuild the autograd.Function

`_aot_stage2c_make_autograd_function` builds an `autograd.Function` whose:

- `forward` runs `compiled_fw_func` and stashes the saved tensors;
- `backward` runs `compiled_bw_func` with the grad_outputs and returns gradients for every input that needed one.

`AOTDispatchAutograd` in `runtime_wrappers.py` is the wrapper that installs this function. Its codegen helpers, `_codegen_compiled_forward`, `_codegen_save_from_forward`, and `_codegen_compiled_backward`, generate straight-line Python for the prologue (RNG restore, input checks), the save step, and the backward prologue/epilogue (mutation of saved inputs, RNG state, gradient post-processing).

Because it is a real `autograd.Function`, everything from section 07 applies: hooks fire, `SavedVariable` versioning applies, and double backward works if the compiled backward is differentiable.

### Runtime wrappers

`_create_runtime_wrapper` and the `run` pipeline stack several wrappers around the compiled function, each with one job:

| Wrapper | Job |
| - | - |
| `AOTDispatchSubclassWrapper` | Unwrap tensor subclasses on input, recreate them on output |
| `AOTDedupeWrapper` | Deduplicate identical inputs by storage |
| `AOTSyntheticBaseWrapper` | Build a synthetic base for aliased inputs so mutations are visible through all aliases |
| `FunctionalizedRngRuntimeWrapper` | Restore and advance RNG state so random ops match eager |
| `RuntimeWrapper` | Replay metadata/data mutations and regenerate aliases; the main epilogue |
| `FakifiedOutWrapper` | Give outputs fake metadata when running under fake mode |
| `AOTDispatchAutograd` | Install the compiled forward and backward as an `autograd.Function` |

`RuntimeWrapper` is the busiest. After the compiled forward returns, it takes the outputs that the graph appended (mutated inputs, bases) and copies them back into the original inputs, then replays each output alias with `gen_alias_from_base` so a returned view really is a view of the right base. `AliasOfInputHandler`, `AliasOfIntermediateHandler`, `IsInputHandler` and `NoopAliasHandler` encode the four cases. The epilogue is codegen'd by `_codegen_epilogue` for speed.

The wrappers as a stack, from the user's call inward:

```mermaid
flowchart TD
    CALL["user call with real tensors"] --> SUB["AOTDispatchSubclassWrapper: unwrap subclasses"]
    SUB --> DED["AOTDedupeWrapper: dedupe by storage"]
    DED --> SYN["AOTSyntheticBaseWrapper: synthetic base for aliased inputs"]
    SYN --> RNG["FunctionalizedRngRuntimeWrapper: restore RNG state"]
    RNG --> AA["AOTDispatchAutograd: autograd.Function"]
    AA --> FW["compiled forward graph"]
    FW --> RT["RuntimeWrapper epilogue: replay mutations and aliases"]
    RT --> FAK["FakifiedOutWrapper: fake metadata if needed"]
    FAK --> OUT["outputs with correct aliasing and grad_fn"]
    AA --> BW["compiled backward graph on .backward()"]
```

### Functionalization details

`create_functionalized_fn` wraps the forward so it operates on functional tensors (`to_fun`) and syncs them back (`from_fun`). `sync_functional_tensor` applies pending updates to the underlying tensor. `create_functional_call` does the same for modules and handles parameters.

The `_AnalyzeCustomOpInputOutputMode` dispatch mode checks custom ops that claim to alias but do not, which would silently break functionalization.

### The autograd cache

`AOTAutogradCache` is a `GuardedCache` keyed by `AOTAutogradCacheDetails`, which extends `FxGraphHashDetails` with the AOT config, the saved-tensors-hook hashes, custom context function hashes, and the aliased-input storage offsets. `autograd_cache_key` builds the key; `AOTAutogradCachePickler` serializes graphs, metadata and configs. `check_cacheable(gm)` rejects graphs with uncacheable nodes (for example `torch._C._autograd....` opaque calls or non-deterministic ops).

A hit returns the compiled callable and the output spec; a miss compiles and stores. `BypassAOTAutogradCache` and `FXGraphCacheMiss` are the two "do not cache" control exceptions. Remote and local caches are selected by `should_use_remote_autograd_cache` / `should_use_local_autograd_cache`.

## Key data structures

| Name | Header | Main fields | Role |
| - | - | - | - |
| `AOTConfig` | `schemas.py` | compilers, partitioner, decompositions, `num_params_buffers`, `aot_id`, `static_input_indices`, `cache_info` | Serializable job description |
| `ViewAndMutationMeta` | `schemas.py` | `input_info`, `output_info`, `num_intermediate_bases`, `traced_tangents`, saved-tensor counts, `tokens`, `static_input_indices` | Everything learned about aliasing and mutation |
| `InputAliasInfo` | `schemas.py` | `requires_grad`, `is_leaf`, `mutates_data`, `mutates_metadata`, `aliases_other_inputs`, `output_is_input`, hidden-mutation flags | Per-input record |
| `OutputAliasInfo` | `schemas.py` | `output_type`, `raw_type`, `requires_grad`, `base_idx` | Per-output record |
| `SubclassMeta` | `schemas.py` | subclass type, creation metadata | Rebuild subclasses |
| `JointFnHandle` | `graph_capture_wrappers.py` | joint graph handle | Tags tangent nodes |
| `MetadataKey` | `functional_utils.py` | shape, stride, storage offset, dtype, device | Metadata comparison |
| `ViewMetaSequence` | `functional_utils.py` | list of view metadata | Replay views |
| `AOTDispatchAutogradCompileSpec` | `runtime_wrappers.py` | compiled fw/bw, metadata, saved counts | Runtime function factory input |
| `AOTAutogradCacheArtifact` | `autograd_cache.py` | `compiled_fw`, `compiled_bw`, metadata | Cache value |

## Pseudocode

```python
# simplified from torch/_functorch/aot_autograd.py and _aot_autograd/

def aot_function(fn, fw_compiler, bw_compiler=None, partition_fn=default_partition):
    key = maybe_autograd_cache_key(fn, config)
    if key and (hit := AOTAutogradCache.load(key)):
        return hit.compiled_fn

    def compiled(*args):
        flat_args, spec = tree_flatten(args)
        # stage 1: metadata
        fw_metadata = run_functionalized_fw_and_collect_metadata(
            fn, flat_args_descs, keep_input_mutations, static_input_indices)
        if not fw_metadata.needs_autograd:
            fw_gm = aot_dispatch_base_graph(fn, flat_args, fw_metadata)
            compiled_fw = fw_compiler(fw_gm)
            return spec.unflatten(compiled_fw(flat_args))
        # stage 2a: joint capture
        joint_gm, fw_outs, joint_inputs = aot_dispatch_autograd_graph(
            fn, flat_args, fw_metadata, config)
        # stage 2b: partition + compile
        fw_gm, bw_gm = partition_fn(joint_gm, joint_inputs,
                                    num_fwd_outputs=len(fw_outs))
        compiled_fw = fw_compiler(fw_gm)
        compiled_bw = bw_compiler(bw_gm)
        # stage 2c: rebuild as autograd.Function
        CompiledFn = make_autograd_function(compiled_fw, compiled_bw, fw_metadata)
        return spec.unflatten(CompiledFn.apply(*flat_args))

    if key:
        AOTAutogradCache.store(key, compiled)
    return compiled


def create_joint(fn, primals_descs, aot_config):
    def inner(primals, tangents):
        outs, tangent_mask = fn(primals)          # functionalized forward
        tangents = [t for t, keep in zip(tangents, tangent_mask) if keep]
        # trace the backward as part of the same FX graph
        grad_outs = torch.autograd.grad(
            [o for o in outs if o.requires_grad],
            [p for p in primals if p.requires_grad],
            tangents, keep_graph=True, create_graph=True, allow_unused=True)
        return outs, grad_outs
    return inner
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `fw_compiler` / `bw_compiler` | `aot_function` | Backends for each half; `bw_compiler` defaults to `fw_compiler` |
| `partition_fn` | `aot_function` | `default_partition`, `min_cut_rematerialization_partition`, or custom |
| `decompositions` | `aot_function` | Shrinks the op set during capture |
| `keep_inference_input_mutations` | `aot_function` | Inference graphs keep data mutations in place |
| `dynamic` / `dynamic_shapes` | `aot_function`, `AOTConfig` | Trace with symbolic shapes |
| `static_input_indices` | `AOTConfig` | Inputs whose mutation must be visible to the caller |
| `disable_functionalization` | `aot_function` | Debug escape hatch |
| `pre_dispatch` | `AOTConfig` | Export-only IR |
| `torch._dynamo.config.autograd_cache` | dynamo config | Enable the AOTAutograd cache |
| `torch._functorch.config.*` | functorch config | Toggles for RNG functionalization, saved-tensor hooks, and more |

## How it connects

- Section 03 and 04: the joint trace records the same generated Autograd kernels, and saved tensors become explicit graph outputs.
- Section 05: the joint trace calls `torch.autograd.grad`, which is the engine from section 05.
- Section 07: `AOTDispatchAutograd` is built on `autograd.Function`, and the subclass wrappers use the same Python binding machinery.
- Section 08: hooks and saved-tensor hooks still apply because the compiled function is a real autograd node.
- Section 11: `torch.func` transforms are the front end; `make_fx` and functionalization come from functorch.
- Section 13: the partitioner decides the fw/bw split.
- Section 14: `torch.compile` calls AOTAutograd as the second step of its pipeline (Dynamo → AOTAutograd → Inductor).

## Not confirmed

- I did not run `aot_function` end to end; the flow is read from the source and the docstrings.
- The exact ordering of runtime wrappers is read from the factory code, not from a runtime trace.
- `ViewAndMutationMeta` has many more fields than the ones listed here; I summarized the ones that the runtime code visibly reads.
- The autograd cache's remote mode and its interaction with `torch._dynamo` cache entries were read only at the function level.
- The `tokens` / effect-token machinery (`EffectTokensWrapper`) is only summarized.
