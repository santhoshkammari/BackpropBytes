# 13. Memory: activation recompute, offload, CUDA graphs

> Scope: `megatron/core/activation_policy/` (`recompute/recompute.py`, `recompute/checkpointing.py`, `recompute/residual_recompute.py`, `offload/fine_grained_activation_offload.py`, `offload/pinned_activation_buffer.py`), the aliases `megatron/core/recompute.py` and `pipeline_parallel/fine_grained_activation_offload.py`, `megatron/core/transformer/cuda_graphs.py`, `megatron/core/full_cuda_graph.py`, and the `recompute_*` / `cuda_graph_*` / `fine_grained_activation_offloading` fields of `transformer_config.py`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    A["activations saved in forward"] --> B{"memory policy"}
    B -->|"recompute"| R["drop some activations, recompute in backward"]
    B -->|"offload"| O["move some activations to pinned CPU memory"]
    B -->|"keep"| K["hold on GPU"]
    R --> RG["granularity: full or selective"]
    RG --> RM["method: uniform or block"]
    RG --> RC["CheckpointFunction / CheckpointWithoutOutput"]
    O --> OF["module-level offload: attn_norm, qkv_linear, core_attn, expert_fc1, ..."]
    OF --> PB["fixed pinned buffer + CUDA/H2D streams"]
    K --> G{"speed"}
    G -->|"CUDA graphs"| CG["capture a layer, a module subset, or the full iteration"]
    CG --> CB["static input/output buffers + graph memory pool"]
```

Three levers trade compute and transfer for memory:
- **Recompute** – save less, redo the forward during backward. Costs FLOPs.
- **Offload** – move activations to CPU RAM. Costs PCIe bandwidth but no FLOPs.
- **CUDA graphs** – not a memory saver by itself, but it forces static buffers and shapes, which is why it lives in this subsystem.

## What this part does

**Inputs:** `TransformerConfig` (recompute granularity/method/modules, offload flags, cuda-graph impl and scope), the pipeline stage, and the layer structure.

**Outputs:** a lower peak GPU memory footprint for the same model, or a faster step at the same memory, while keeping the math identical.

The subsystem is spread over three places:
1. **`activation_policy/recompute/`** – the checkpointing autograd functions and the layer-loop driver.
2. **`activation_policy/offload/`** – the module-level CPU offload with pinned buffers and its own CUDA streams.
3. **`transformer/cuda_graphs.py` + `full_cuda_graph.py`** – graph capture and replay for training and inference.

## File map

| Path | What it is |
| - | - |
| `activation_policy/recompute/recompute.py` (276 lines) | `checkpointed_forward()`: walks the layers, deciding which ranges are checkpointed; `custom(start, end)` and `chunk_runner(start, end, use_checkpoint)`. |
| `activation_policy/recompute/checkpointing.py` (801 lines) | `CheckpointFunction` (the autograd checkpoint), `checkpoint()`, `precision_aware_checkpoint()`, `CheckpointWithoutOutput`, `CheckpointWithoutOutputManager`, `_RecomputeRegion`, `_TERecomputeContext`. |
| `activation_policy/recompute/residual_recompute.py` (170 lines) | Replay of wide-residual reads/writes and connected norms. |
| `activation_policy/offload/fine_grained_activation_offload.py` (1712 lines) | `PipelineOffloadManager`, `ChunkOffloadHandler`, `OffloadTensorPool`, `OffloadTensorGroup`, `FineGrainedActivationOffloadingInterface`, group commit/start autograd functions. |
| `activation_policy/offload/pinned_activation_buffer.py` (205 lines) | `PinnedActivationBuffer`: one fixed `cudaHostAlloc` buffer, packed and reused, graph-safe. |
| `transformer/cuda_graphs.py` (4228 lines) | `CudaGraphManager`, `_CudaGraphRunner`, `TECudaGraphHelper`, `_CudagraphRecordNode`, `_CudagraphReplayNode`, `create_cudagraphs()`, `delete_cuda_graphs()`, THD metadata handling, TE layer pairs. |
| `full_cuda_graph.py` (422 lines) | `FullCudaGraphWrapper`, `StaticBufferLoader`, `FullIterationGradCopy`, graph pools. |
| `megatron/core/recompute.py`, `pipeline_parallel/fine_grained_activation_offload.py` | 9-line aliases that re-export the moved modules. |

## How it works, step by step

### 1. Full vs selective recompute

`recompute_granularity` (`transformer_config.py:703`):

| Value | Meaning |
| - | - |
| `None` | Save every activation. |
| `full` | Checkpoint every transformer layer: the whole layer's forward is redone in backward. |
| `selective` | Checkpoint only the submodules listed in `recompute_modules`. Default `["core_attn"]`: attention's softmax/`Q@K^T`/`@V` is the memory-heavy, compute-light part, so recomputing it is the best trade (the "reducing activation recomputation" idea, arXiv 2205.05198). |

`recompute_modules` (`:731`) also accepts `mlp`, `moe`, `shared_experts`, `moe_act`, `layernorm`, `mla_up_proj`, `gdn`, `dsa_indexer_k`, `dsa_selected_scores`, `residual_stream`, and more. Each is a `CheckpointWithoutOutput` around one module.

`recompute_method` (`:714`) decides *which layers*:
- `uniform`: split all layers into chunks of `recompute_num_layers` and checkpoint every chunk.
- `block`: checkpoint the first `recompute_num_layers` layers of each pipeline stage, leave the rest.

`checkpointed_forward()` (`recompute.py:19`) implements this: it builds a list of layer indices to checkpoint (`custom(start, end)`) and calls `chunk_runner(start, end, use_checkpoint)`, which runs the layers either normally or inside `checkpoint()`.

### 2. The checkpoint autograd function

`CheckpointFunction` (`checkpointing.py:177`) is the classic `torch.utils.checkpoint` idea, extended:

```python
class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, ...):
        ctx.save_for_backward(*inputs)      # save inputs only
        with torch.no_grad():               # do not keep the graph
            outputs = run_function(*inputs)
        return outputs
    @staticmethod
    def backward(ctx, *grad_outputs):
        inputs = ctx.saved_tensors
        with torch.enable_grad():           # recompute forward WITH the graph
            outputs = run_function(*inputs)
        torch.autograd.backward(outputs, grad_outputs)
        return (None, *input_grads)
```

The output of the forward is discarded after use; only the inputs are kept. That is why a checkpointed layer's activation memory drops from "everything inside" to "its input".

`CheckpointWithoutOutput` (`:632`) goes one step further for small modules such as layernorms: it checkpoints a module but does not keep its output tensor alive either. `CheckpointWithoutOutputManager` (`:587`) coordinates several of them inside one layer, so a group of saved tensors can be recomputed together.

`precision_aware_checkpoint()` (`:756`) is the fp8-aware variant: for quantized ops it saves the original high-precision input instead of the quantized one (or the reverse), so the recompute produces the same numerics.

### 3. Distributed saved activations

`distribute_saved_activations` (`transformer_config.py:728`): when set, the activations saved for recompute are spread over the model-parallel group instead of kept on the rank that produced them. Each rank stores a slice and fetches the rest when it recomputes. Memory per rank drops by the TP/PP degree at the cost of extra communication.

### 4. Fine-grained activation offload

The offload path (`fine_grained_activation_offload.py`) is the module-level alternative to recompute:

- `FineGrainedActivationOffloadingInterface` (`:1628`) is the context manager a module wraps around its input: `with off_interface(offload, tensor, name) as x:`.
- `PipelineOffloadManager` (`:519`) is a singleton per process. It owns one `ChunkOffloadHandler` (`:956`) per (pipeline rank, virtual pipeline stage), initialized at the start of each microbatch forward (`init_chunk_handler`).
- `OffloadTensorPool` (`:154`) and `OffloadTensorGroup` (`:457`) manage the pinned host memory.
- `PinnedActivationBuffer` (`pinned_activation_buffer.py:40`) is one fixed-size `cudaHostAlloc` region (not the PyTorch pinned allocator, which rounds to powers of two). Activations are packed into it, read back over H2D, and the buffer is reused. Because addresses are stable, captured CUDA graphs can replay without Python allocation bookkeeping.

`offload_modules` (`transformer_config.py:1906`) selects what to offload: `attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act`, `fused_group_mlp`, `fused_moe_op`, `gdp_qkv`, `shortcut_post_norm`. `min_offloaded_tensor_size` (`:1933`) skips small tensors; `delta_offload_bytes_across_pp_ranks` (`:1942`) evens out the offload volume across pipeline stages; `delay_offload_until_cuda_graph` (`:1936`) defers work to graph replay for less CPU overhead.

The optimizer's own CPU offload (`HybridDeviceOptimizer`, section 10) is the coarse, weight-level cousin of this.

### 5. CUDA graphs

`cuda_graph_impl` (`transformer_config.py:1464`) has four values:

| Value | What is captured |
| - | - |
| `none` | Nothing. |
| `local` | Megatron's own graphs, per graphable module. Training coverage comes from `cuda_graph_modules`; inference coverage from `inference_cuda_graph_scope` (`layer` or `block`). |
| `transformer_engine` | TE's `make_graphed_callables()` per layer (`TECudaGraphHelper`, `cuda_graphs.py:2987`). Inference graphs are not supported. |
| `full_iteration` | One graph for the whole forward-backward path of an iteration, excluding the optimizer step (`FullCudaGraphWrapper`, `full_cuda_graph.py:248`). |

`cuda_graph_modules` (`:1487`) chooses what a per-layer graph covers: `attn`, `mlp`, `moe`, `moe_router`, `moe_preprocess`, `mamba`, or an empty list for the whole layer. This is what enables partial MoE capture (section 09).

How capture works (`CudaGraphManager`, `cuda_graphs.py:2163`; `_CudaGraphRunner`, `:1190`):
1. **Warmup** – run the module eagerly a few times on a private stream, with RNG and allocator state made graph-safe (`_ensure_generator_state_is_cudagraph_safe`).
2. **Capture** – record the module's ops into a `torch.cuda.CUDAGraph` with a dedicated memory pool. All input and output tensors must be static buffers allocated from that pool (`CudagraphBufferMetadata`, `ArgMetadata`, `alloc_tensor_from_graph_mempool`).
3. **Replay** – on later calls, copy real inputs into the static input buffers, `graph.replay()`, and read the static outputs. `_CudagraphRecordNode` / `_CudagraphReplayNode` are autograd Functions that splice the graph into the surrounding eager graph.

For `full_iteration`, `StaticBufferLoader` (`full_cuda_graph.py:206`) copies each microbatch's data into static buffers, `FullIterationGradCopy` (`:69`) handles gradient accumulation, and a shared graph pool (`get_shared_graph_pool`) keeps memory from growing across iterations. Graphs are torn down by `delete_cuda_graphs()` / `release_all_cuda_graphs()`, for example when a sequence length changes.

The hard requirement is **static shapes**. That is why THD packed-sequence metadata has a fixed capacity (`cuda_graph_thd_max_packed_sequences`, `:1479`) and why dynamic CP or changing batch sizes force a graph rebuild.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `CheckpointFunction` | `checkpointing.py:177` | Saved inputs; `run_function`; recompute in backward. |
| `CheckpointWithoutOutput` | `checkpointing.py:632` | Checkpointed module call whose output is not retained. |
| `PipelineOffloadManager` | `fine_grained_activation_offload.py:519` | Singleton: chunk handlers per (pp rank, vp stage), streams, pools. |
| `ChunkOffloadHandler` | `fine_grained_activation_offload.py:956` | Per-stage offload/reload schedule, pinned buffer chunks, events. |
| `PinnedActivationBuffer` | `pinned_activation_buffer.py:40` | Fixed host address range, allocation cursor, per-capture ranges, readers. |
| `CudaGraphManager` | `cuda_graphs.py:2163` | Graph runners per module, static input/output buffers, capture/replay state. |
| `_CudaGraphRunner` | `cuda_graphs.py:1190` | One graph: captured callable, input/output metadata, memory pool, warmup count. |
| `FullCudaGraphWrapper` | `full_cuda_graph.py:248` | `forward_backward_func`, `static_loader`, per-mode graph and result slots. |

## Pseudocode

```python
# ---- recompute ----
def train_step(layers, x):
    x = checkpointed_forward(layers, x, checkpoint=True, method="uniform", num_layers=1)
    return x

def checkpointed_forward(layers, x, ...):
    for start, end, use_ckpt in chunk_plan(len(layers), method, num_layers):
        x = chunk_runner(layers, start, end, x, use_checkpoint=use_ckpt)
    return x

def checkpoint(run_function, *inputs):
    return CheckpointFunction.apply(run_function, *inputs)
    # forward: save inputs, run under no_grad
    # backward: re-run with grad, then backprop the saved grad_outputs

# ---- offload ----
with off_interface(offload=True, tensor=x, name="qkv_linear") as x:
    x = qkv_linear(x)
# Manager: pack x into the pinned buffer now; H2D copy back in the backward;
# the group commit waits for all readers before the buffer is reused.

# ---- cuda graph ----
manager = CudaGraphManager(module=layer, config=config)
for _ in range(warmup):
    manager(z)                       # eager, static buffers
manager.capture()                    # torch.cuda.graph(g, pool=...)
for step in training:
    out = manager(z)                 # copy-in, replay, copy-out
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--recompute-granularity` | `recompute_granularity` | `full`, `selective`, or unset. |
| `--recompute-method`, `--recompute-num-layers` | `recompute_method`, `recompute_num_layers` | `uniform` / `block` and how many layers. |
| `--recompute-modules` | `recompute_modules` | Which submodules to checkpoint under `selective`. |
| `--distribute-saved-activations` | `distribute_saved_activations` | Spread saved activations over the model-parallel group. |
| `--fine-grained-activation-offloading`, `--offload-modules` | offload config | Enable module-level CPU offload and pick modules. |
| `--min-offloaded-tensor-size` | `min_offloaded_tensor_size` | Skip small activations. |
| `--delay-offload-until-cuda-graph` | `delay_offload_until_cuda_graph` | Defer offload to graph replay. |
| `--activation-offload-fraction`, `--offload-max-inflight`, `--offload-buffer-size-gib` | offload config | How much to offload and with what buffer budget. |
| `--cuda-graph-impl` | `cuda_graph_impl` | `none`, `local`, `transformer_engine`, `full_iteration`. |
| `--cuda-graph-modules` | `cuda_graph_modules` | `attn`, `mlp`, `moe`, `moe_router`, `moe_preprocess`, `mamba`, or empty for all. |
| `--inference-cuda-graph-scope` | `inference_cuda_graph_scope` | `none`, `layer`, `block` for inference. |
| `--cuda-graph-thd-max-packed-sequences` | THD capacity | Fixes packed-sequence metadata shapes for capture. |
| `--residual-stream-recompute-num-layers` | `residual_stream_recompute_num_layers` | Recompute wide-residual streams for N layers. |

## How it connects

- **Gets from §04:** activation memory is dominated by in-flight microbatches in the pipeline schedule; recompute and offload shrink each microbatch.
- **Gets from §06:** packed sequences and THD metadata must be shape-stable for CUDA graph capture.
- **Gets from §07:** the layer is where `CheckpointWithoutOutput` wraps norms, attention and MLP, and where graphable modules are marked.
- **Gets from §09:** MoE has its own recompute modules (`moe`, `moe_act`, `shared_experts`) and partial graph capture (`moe_router`, `moe_preprocess`); paged stash is another memory lever.
- **Gets from §10:** the optimizer step is excluded from `full_iteration` graphs; CPU offload of optimizer state is the weight-level counterpart.
- **Gives to §14:** inference CUDA graphs (`inference_cuda_graph_scope`) are a decode-latency optimization.
- **Gives to §12:** activation policy flags are part of the saved args, so a resumed run keeps the same memory behavior.

## Not confirmed

- I did not run any of these modes. The behavior is read from the code and the config docstrings.
- CUDA graph capture is picky about RNG, allocator and stream state. I described the mechanism, but the exact set of graphable modules depends on the installed PyTorch and Transformer Engine versions.
- Offload performance depends on PCIe/NVLink topology and the pinned buffer size; I did not measure it.
- `residual_recompute.py` is specifically for wide-residual (hyper-connection) models; I read its purpose, not every replay kernel.
