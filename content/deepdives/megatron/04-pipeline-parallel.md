# 04. Pipeline parallelism: stages, micro-batches and the 1F1B schedule

> Scope: `megatron/core/pipeline_parallel/` (all files: `schedules.py`, `p2p_communication.py`, `combined_1f1b.py`, `multimodule_communicator.py`, `bridge_communicator.py`, `pinned_activation_buffer.py`, `fine_grained_activation_offload.py`, `utils.py`). Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
sequenceDiagram
    participant S0 as Stage 0
    participant S1 as Stage 1
    participant S2 as Stage 2
    participant S3 as Stage 3
    Note over S0,S3: warmup: fill the pipe
    S0->>S1: F0
    S0->>S1: F1
    S1->>S2: F0
    S0->>S1: F2
    S1->>S2: F1
    S2->>S3: F0
    Note over S0,S3: steady state 1F1B
    S3->>S2: B0
    S2->>S1: B0
    S1->>S0: B0
    Note over S0,S3: cooldown: drain the pipe
    S3->>S2: B1
    S2->>S1: B1
    S1->>S0: B1
```

Pipeline parallelism (PP) splits the model by layers into stages, one stage per group of GPUs. Stage 0 runs the first layers, stage 1 the next, and so on. A micro-batch flows forward from stage to stage, and its gradients flow backward.

The key schedule is **1F1B**: one forward, then one backward. After a warmup that fills the pipeline, each stage alternates one forward pass and one backward pass. This keeps every stage busy and limits how many activations must be held in memory. The time a stage waits for work is the **bubble**.

## What this part does

**Inputs:** a model split into pipeline stages (`config.pipeline_model_parallel_size`), a data iterator, a `forward_step_func`, and the number of micro-batches.

**Outputs:** the losses from the last stage, gradients for every parameter, and the side effects of the optimizer hooks (gradient sync enabled or disabled at the right times).

The schedule decides:
- Which micro-batch runs forward or backward at each moment.
- When to send and receive tensors with the previous and next stage.
- When to enable asynchronous gradient reduction (`no_sync` off), so it overlaps with the bubble.

## File map

| Path | What it is |
| - | - |
| `schedules.py` (2602 lines) | `get_forward_backward_func()`, `forward_backward_no_pipelining()`, `forward_backward_pipelining_without_interleaving()` (1F1B), `forward_backward_pipelining_with_interleaving()` (virtual PP), `forward_step()`, `backward_step()`. |
| `p2p_communication.py` (667 lines) | `P2PCommunicator`: send/recv of activations and gradients between stages, batched point-to-point ops, ring exchange, shape exchange. |
| `combined_1f1b.py` | A schedule plan that fuses forward and backward nodes, used with MoE expert-parallel communication overlap and no-pipeline cases. |
| `multimodule_communicator.py` | `MultiModulePipelineCommunicator` for models with several modules on different grids (for example vision + language). |
| `bridge_communicator.py` | Communicator for the Megatron Bridge path. |
| `pinned_activation_buffer.py` | Pinned host-memory buffer for activation offload. |
| `fine_grained_activation_offload.py` | Alias of the module in `megatron/core/activation_policy/offload/`. |
| `utils.py` | `ScheduleNode`, `AbstractSchedulePlan`, stream helpers for the combined schedule. |

## How it works, step by step

### 1. Choosing a schedule

`get_forward_backward_func()` (`schedules.py:54`) picks one of three functions:

| Condition | Function |
| - | - |
| `pp_size == 1` | `forward_backward_no_pipelining` |
| `pp_size > 1`, no virtual pipeline | `forward_backward_pipelining_without_interleaving` |
| `pp_size > 1`, `vp_size` set | `forward_backward_pipelining_with_interleaving` |
| Multi-module collection | `forward_backward_pipelining_without_interleaving` (cross-grid) |

The training loop calls the returned function once per iteration (section 01).

### 2. Warmup, steady state, cooldown

`forward_backward_pipelining_without_interleaving()` (line 2220) computes:

```python
num_warmup_microbatches = total_stages - current_stage - 1
num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)
num_microbatches_remaining = num_microbatches - num_warmup_microbatches
```

Stage 0 has the most warmup work; the last stage has none. Then:

- **Warmup:** only forward passes. Each one receives an activation from the previous stage (except stage 0), runs `forward_step()`, and sends the output to the next stage (except the last stage). Input and output tensors are kept in `input_tensors` and `output_tensors` for later backward.
- **Steady state:** for each remaining micro-batch, run one forward and one backward. The forward sends its output and receives the next gradient (`send_forward_recv_backward`). The backward pops the oldest saved tensors, computes the gradient, and either sends it or sends it and receives the next forward input (`send_backward_recv_forward`).
- **Cooldown:** only backward passes, draining the saved tensors.

At the end, `finalize_model_grads_func()` runs the full gradient reduction: DP all-reduce or reduce-scatter, sequence-parallel LayerNorm all-reduce, and embedding all-reduce.

### 3. Point-to-point communication

`P2PCommunicator` (`p2p_communication.py:148`) knows the previous and next global rank in the pipeline group. Its methods are `recv_forward`, `send_forward`, `send_forward_recv_backward`, `send_backward`, `send_backward_recv_forward`, and `recv_backward`.

Two optimizations:
- **Batched P2P:** `_batched_p2p_ops()` starts all needed sends and receives at once (`_p2p_ops`), then waits for them together. This hides latency.
- **Ring exchange:** with `config.use_ring_exchange_p2p`, `torch.distributed.ring_exchange()` does both directions in one call.

When sequence lengths change between micro-batches, `_communicate_shapes()` first exchanges three integers (shape) between neighbors, so each stage allocates the right receive buffer.

### 4. Overlapping communication with compute

With `overlap_p2p_comm` (default true, disabled by `--no-overlap-p2p-communication`), a stage starts the send of its output and the receive of the next gradient before doing local work. The schedule also plays with `no_sync_context`: gradient reduction is disabled during the warmup and most of the steady state, then enabled for the last backward pass, so the DP all-reduce overlaps with the pipeline bubble.

`batch_p2p_comm` is the alternative: batch the sends and receives of a step. The code forbids using both `overlap_p2p_comm` and `batch_p2p_comm` together (`schedules.py:1125`).

### 5. Interleaved (virtual) pipeline parallelism

With `--virtual-pipeline-model-parallel-size V`, each rank holds `V` model chunks. The layers are assigned round-robin: rank 0 gets layers 1-2 and 9-10, for example (the docstring of `initialize_model_parallel` shows the exact mapping). The schedule table (`get_schedule_table()`, line 1027) lists, for each step, which chunk runs forward or backward. The gain: the bubble shrinks from `(p-1)` steps to about `(p-1)/V`, because a chunk's backward can start while another chunk is in forward. The cost: more P2P communication and more bookkeeping.

`get_pp_rank_microbatches()` (line 967) computes the per-chunk micro-batch counts. `microbatch_group_size_per_vp_stage` controls how many micro-batches are grouped per virtual stage.

### 6. Combined 1F1B

`combined_1f1b.py` builds a schedule plan (`AbstractSchedulePlan`, `ScheduleNode`) instead of the hand-written loops. It exists to interleave the forward and backward compute with MoE expert-parallel all-to-all communication, and for the "no pipelining" case where a single stage still wants the combined plan. The helpers `get_comp_stream()` and `set_streams()` in `utils.py` put compute and communication on different CUDA streams.

### 7. Activation memory

The schedule holds `input_tensors` and `output_tensors` for all in-flight micro-batches. With 1F1B that is at most `num_warmup_microbatches + 1` per stage. `deallocate_output_tensor()` (line 196) keeps only the autograd metadata of an output after it is sent, which saves memory. `num_microbatches_with_partial_activation_checkpoints` chooses which in-flight micro-batches checkpoint all layers.

### 8. Which schedule runs?

`get_forward_backward_func(pp_size, vp_size, schedule_pg_collection)` (`schedules.py:54`) picks it:

| Condition | Function |
| - | - |
| `pp_size == 1` | `forward_backward_no_pipelining` |
| `pp_size > 1`, no virtual pipeline size | `forward_backward_pipelining_without_interleaving` (1F1B) |
| `pp_size > 1`, `vp_size` set | `forward_backward_pipelining_with_interleaving` |
| A `MultiModuleProcessGroupCollection` is passed | `forward_backward_pipelining_without_interleaving` (the bridge schedule) |

`vp_size` is the virtual pipeline size, the number of model chunks per rank. When both arguments are `None`, the function reads the global parallel state. The training loop calls it in `_get_forward_backward_func()` (`training.py:4719`), and `combined_1f1b` can replace it when MoE communication overlap is on.

### 9. What crosses a pipeline boundary

A stage sends one tensor per micro-batch in each direction:

- **Forward:** the activation after this stage's last layer, shape `[seq, micro_batch, hidden]`.
  - `seq` is divided by the CP size (§06) and, with sequence parallelism, by the TP size (§03).
  - `hidden` is `config.hidden_size`, multiplied by the number of residual streams when multi-head-connection (mHC) layouts are enabled.
- **Backward:** the gradient of that activation, same shape.

`P2PCommunicator` (`p2p_communication.py:148`) knows the previous and next global ranks from the PP group. It calls batched `isend`/`irecv` (`_batched_p2p_ops`, line 22) or `torch.distributed.ring_exchange` (`use_ring_exchange_p2p`), which sends and receives in one call. It can send to the previous stage and receive from the next at the same time (`send_backward_recv_forward`), so the two directions do not serialize.

When sequence lengths vary, the exact shape is not known in advance. The communicator first exchanges a 3-int64 shape tensor (`_communicate_shapes`, line 194), then allocates and receives the real tensor. With `variable_seq_lengths`, `get_tensor_shapes()` returns `()` and the shapes come from that exchange.

The first stage owns the embedding, the last stage owns the final norm, the LM head and the loss. The loss is computed on the last stage only; the backward of the loss starts there and flows back through the stages.

### 10. The interleaved schedule table

In interleaved mode, each rank owns `vp_size` model chunks, and the pipeline has `pp_size * vp_size` logical stages. `get_schedule_table(num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage)` (`schedules.py:1027`) returns the list of `(microbatch_id, model_chunk_id)` pairs in execution order: for each group of micro-batches, all chunks run that group, then the next group. This table is what the loop follows.

Interleaving lowers the bubble: a rank can work on chunk 1 of micro-batch 0 while chunk 0 of micro-batch 1 is in flight. The costs are more point-to-point messages, more activation buffers, and a more complex schedule. `pipeline_model_parallel_layout` (§07) decides how many layers each chunk gets.

## Key data structures

| Name | File | Main fields / methods |
| - | - | - |
| `P2PCommunicator` | `p2p_communication.py:148` | `pp_group`, `config`, `next_rank`, `prev_rank`, `virtual_pipeline_model_parallel_size`; `recv_forward`, `send_forward`, `send_backward`, `send_forward_recv_backward`, `send_backward_recv_forward`. |
| `MultiModulePipelineCommunicator` | `multimodule_communicator.py` | `rank_module_map`, `is_module_pp_first_stage()`, `set_forward_only()`. |
| `ScheduleNode` | `pipeline_parallel/utils.py` | One node (forward or backward) of a combined schedule. |
| `AbstractSchedulePlan` | `pipeline_parallel/utils.py` | The list of nodes and their order. |
| `PinnedActivationBuffer` | `pinned_activation_buffer.py` | Host-side pinned memory for offloaded activations. |

## Pseudocode

Simplified from `forward_backward_pipelining_without_interleaving()`:

```python
# this stage's place in the pipe
warmup = min(pp_size - pp_rank - 1, num_microbatches)
remaining = num_microbatches - warmup
inputs, outputs = [], []
disable_grad_sync()                     # no DP reduction during warmup

for i in range(warmup):                 # fill
    x = recv_forward() if not first_stage else None
    y = forward_step(x)                # model layers of this stage
    send_forward(y) if not last_stage else None
    inputs.append(x); outputs.append(y)

x = recv_forward() if remaining else None
for i in range(remaining):             # steady state: one forward, one backward
    y = forward_step(x)
    if last_stage:
        g = recv_backward()            # gradient from the loss
    else:
        g = send_forward_recv_backward(y)
    inputs.append(x); outputs.append(y)
    x0, y0 = inputs.pop(0), outputs.pop(0)
    if i == remaining - 1 and warmup == 0:
        enable_grad_sync()
    gx = backward_step(x0, y0, g)
    if i == remaining - 1:
        send_backward(gx) if not first_stage else None
    else:
        x = send_backward_recv_forward(gx)

for i in range(warmup):                 # drain
    if i == warmup - 1:
        enable_grad_sync()
    x0, y0 = inputs.pop(0), outputs.pop(0)
    g = recv_backward()
    gx = backward_step(x0, y0, g)
    send_backward(gx) if not first_stage else None

finalize_model_grads(model)             # DP + SP + embedding reductions
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--pipeline-model-parallel-size` | `TransformerConfig.pipeline_model_parallel_size` | Number of stages. |
| `--virtual-pipeline-model-parallel-size`, `--num-layers-per-virtual-pipeline-stage`, `--num-virtual-stages-per-pipeline-rank` | `TransformerConfig.virtual_pipeline_model_parallel_size` | Virtual stages per rank. |
| `--microbatch-group-size-per-virtual-pipeline-stage` | `TransformerConfig.microbatch_group_size_per_vp_stage` | Micro-batches per virtual stage in the interleaved table. |
| `--pipeline-model-parallel-layout` | `TransformerConfig.pipeline_model_parallel_layout` | Explicit stage layout string, for example `"E|(t|)*3,m|m||L"`. |
| `--overlap-p2p-communication` (default on; disable with `--no-overlap-p2p-communication`) | `TransformerConfig.overlap_p2p_comm` | Overlap P2P with compute. |
| `--pipeline-model-parallel-comm-backend` | `TransformerConfig.pipeline_model_parallel_comm_backend` | NCCL or another backend for P2P. |
| `--deallocate-pipeline-outputs` | `TransformerConfig.deallocate_pipeline_outputs` | Free output data after send. |
| `--num-microbatches-with-partial-activation-checkpoints` | `TransformerConfig.num_microbatches_with_partial_activation_checkpoints` | Partial checkpointing window. |

## How it connects

- **Gets from §02:** the `pp` group, and the TP/CP groups used to compute tensor shapes.
- **Gets from §01:** `forward_step_func`, the data iterators, `num_microbatches` and the model list.
- **Gives to §05:** it calls `no_sync_func` / `grad_sync_func`, so DDP reduction overlaps with the bubble.
- **Gives to §13:** it decides how many activations are alive, which is the main memory constraint in PP.
- **Gives to §09:** the combined schedule can overlap expert-parallel all-to-all with compute.

## Not confirmed

- I did not run a multi-stage job, so the bubble numbers are the standard formula, not a measurement from this code.
- The exact stream choreography in `combined_1f1b.py` is large and GPU-dependent; I read its structure and helpers, not every path.
